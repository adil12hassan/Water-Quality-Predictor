"""
AI-Based Water Quality Prediction System
=========================================
Predicts whether a water sample is Potable (1) or Not Potable (0).

Usage:
    python water_quality_prediction.py                       # uses water_potability.csv
    python water_quality_prediction.py --data path/to/file.csv

Outputs (saved in ./outputs):
    water_quality_model.joblib, metrics.txt, and PNG visualizations
    (class distribution, correlation heatmap, confusion matrix, ROC, feature importance)
"""

import argparse
import os
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 0. CONFIGURATION
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Potability"
FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "water_quality_model.joblib")

np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")


def save_fig(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   [saved] {path}")


# --------------------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    # Tolerate small naming differences (case / spaces / underscores)
    df.columns = [c.strip() for c in df.columns]
    lookup = {re.sub(r"[^a-z]", "", c.lower()): c for c in FEATURES + [TARGET]}
    df = df.rename(
        columns={
            c: lookup[re.sub(r"[^a-z]", "", c.lower())]
            for c in df.columns
            if re.sub(r"[^a-z]", "", c.lower()) in lookup
        }
    )
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    return df


# --------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------------------------------
def explore(df):
    print("\n" + "=" * 70 + "\nEXPLORATORY DATA ANALYSIS\n" + "=" * 70)
    print("\nDATASET INFO")
    print(f"  Total records  : {len(df)}")
    print(f"  Total Features : {len(FEATURES)}")
    print(f"  Missing Values : {int(df[FEATURES].isnull().sum().sum())}")
    print(f"\nShape: {df.shape}")
    print("\nMissing values per column:")
    print(df.isnull().sum())

    counts = df[TARGET].value_counts().sort_index()
    pct = df[TARGET].value_counts(normalize=True).sort_index() * 100
    print("\nClass distribution:")
    for k in counts.index:
        label = "Potable" if k == 1 else "Not Potable"
        print(f"  {k} ({label}): {counts[k]} samples ({pct[k]:.1f}%)")
    print(
        "  -> Classes are imbalanced, so accuracy alone is NOT enough; "
        "precision, recall and F1 are reported."
    )

    # Visualization 1: class distribution
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=TARGET, data=df, palette=["#d9534f", "#5cb85c"])
    ax.set_xticklabels(["Not Potable (0)", "Potable (1)"])
    ax.set_title("Class Distribution of Water Potability")
    for p in ax.patches:
        ax.annotate(
            int(p.get_height()),
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center",
            va="bottom",
        )
    save_fig("01_class_distribution.png")

    # Visualization 2: correlation heatmap
    plt.figure(figsize=(9, 7))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    save_fig("02_correlation_heatmap.png")

    # Visualization 3: feature distributions by class
    df.melt(id_vars=TARGET, value_vars=FEATURES)
    g = sns.FacetGrid(
        df.melt(id_vars=TARGET, value_vars=FEATURES),
        col="variable",
        col_wrap=3,
        sharex=False,
        sharey=False,
        hue=TARGET,
        palette=["#d9534f", "#5cb85c"],
        height=3,
    )
    g.map(sns.kdeplot, "value", fill=True, alpha=0.4)
    g.add_legend(title="Potability")
    save_fig("03_feature_distributions.png")


# --------------------------------------------------------------------------
# 3. PREPROCESSING + MODEL PIPELINES
#    Imputer and scaler live INSIDE the pipeline, so they are fit on the
#    training data only (also inside each CV fold) -> no data leakage.
# --------------------------------------------------------------------------
def make_pipeline(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def select_and_train(X_train, y_train):
    print(
        "\n"
        + "=" * 70
        + "\nMODEL TRAINING & SELECTION (5-fold stratified CV, F1)\n"
        + "=" * 70
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "Logistic Regression": make_pipeline(
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            )
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        print(f"  {name:<22} CV F1 = {scores.mean():.3f} (+/- {scores.std():.3f})")

    # Hyper-parameter tuning of Random Forest (training data only)
    print("\nTuning Random Forest with GridSearchCV ...")
    grid = GridSearchCV(
        make_pipeline(
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            )
        ),
        param_grid={
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 3],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"  Best params : {grid.best_params_}")
    print(f"  Best CV F1  : {grid.best_score_:.3f}")
    return grid.best_estimator_


# --------------------------------------------------------------------------
# 4. EVALUATION
# --------------------------------------------------------------------------
def evaluate(model, X_test, y_test):
    print("\n" + "=" * 70 + "\nEVALUATION ON HELD-OUT TEST SET (20%)\n" + "=" * 70)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    report = (
        f"Accuracy  : {acc:.4f}\nPrecision : {prec:.4f}\n"
        f"Recall    : {rec:.4f}\nF1-score  : {f1:.4f}\nROC-AUC   : {auc:.4f}\n\n"
        f"Confusion Matrix (rows=actual, cols=predicted):\n{cm}\n\n"
        f"Classification Report:\n"
        f"{classification_report(y_test, y_pred, target_names=['Not Potable', 'Potable'], zero_division=0)}"
    )
    print(report)
    with open(os.path.join(OUTPUT_DIR, "metrics.txt"), "w") as f:
        f.write(report)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["Not Potable", "Potable"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion Matrix (Test Set)")
    save_fig("04_confusion_matrix.png")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(5.5, 4.5))
    plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    save_fig("05_roc_curve.png")

    # Feature importance
    rf = model.named_steps["model"]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(7, 4.5))
    imp.plot(kind="barh", color="#337ab7")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    save_fig("06_feature_importance.png")


# --------------------------------------------------------------------------
# 5. PREDICTION FUNCTION FOR NEW SAMPLES
#    Uses the saved pipeline, so the same imputation/scaling and the same
#    feature order as training are applied automatically.
# --------------------------------------------------------------------------
def _norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


_ALIASES = {_norm(f): f for f in FEATURES}
_ALIASES["organiccarbon"] = "Organic_carbon"
_ALIASES["trihalomethane"] = "Trihalomethanes"


def predict_water_quality(sample, model=None):
    """Predict potability for ONE new water sample (dict of feature -> value)."""
    if model is None:
        model = joblib.load(MODEL_PATH)

    row = {_ALIASES[_norm(k)]: v for k, v in sample.items() if _norm(k) in _ALIASES}
    absent = [f for f in FEATURES if f not in row]
    if absent:
        raise ValueError(f"Sample is missing features: {absent}")

    X_new = pd.DataFrame([row])[FEATURES]  # enforce training feature order
    label = int(model.predict(X_new)[0])
    prob_potable = float(model.predict_proba(X_new)[0, 1])
    confidence = prob_potable if label == 1 else 1 - prob_potable

    result = {
        "predicted_class": "Potable" if label == 1 else "Not Potable",
        "predicted_label": label,
        "probability_potable": prob_potable,
        "confidence": confidence,
    }
    print("\n" + "=" * 70 + "\nNEW WATER SAMPLE PREDICTION\n" + "=" * 70)
    print("Input (9 water quality measurements):")
    for feat in FEATURES:
        print(f"  {feat:<16}: {row[feat]}")
    print()
    print(f"Predicted Class        : {result['predicted_class']}")
    print(f"Predicted Class Label  : {result['predicted_label']}")
    print(f"P(Potable)             : {prob_potable:.4f}")
    print(f"Prediction Confidence  : {confidence * 100:.2f}%")
    return result


# --------------------------------------------------------------------------
# 6. MAIN
# --------------------------------------------------------------------------
def main(data_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data(data_path)
    explore(df)

    # Features only; Potability is never used as an input (no leakage)
    X, y = df[FEATURES], df[TARGET]

    # 80:20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print(
        f"Train class ratio: {y_train.mean():.3f} | Test class ratio: {y_test.mean():.3f}"
    )

    model = select_and_train(X_train, y_train)
    evaluate(model, X_test, y_test)

    joblib.dump(model, MODEL_PATH)
    print(f"\n[saved] trained model -> {MODEL_PATH}")

    # Demonstration: new water sample from the paper
    new_sample = {
        "ph": 7.2,
        "Hardness": 180.0,
        "Solids": 15000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic Carbon": 12.0,
        "Trihalomethane": 65.0,
        "Turbidity": 3.5,
    }
    predict_water_quality(new_sample, model=joblib.load(MODEL_PATH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="water_potability.csv",
        help="Path to the Kaggle water_potability.csv file",
    )
    args = parser.parse_args()
    main(args.data)
