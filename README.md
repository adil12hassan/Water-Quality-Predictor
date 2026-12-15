# AI-Based Water Quality Prediction System

Predicts whether a water sample is **Potable (1)** or **Not Potable (0)** from nine chemical and physical measurements, using machine learning.

## 1. Problem Statement
Access to clean drinking water is an important public-health concern. Water testing labs measure chemical and physical properties of water samples to assess their quality. This project learns from historical measurements and predicts whether a sample is labelled potable or not potable in the supplied dataset.

## 2. Dataset
- **Source:** Kaggle, *Water Quality / Water Potability* (`water_potability.csv`)
- **Records:** 3,276
- **Features (9):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Target:** `Potability` (1 = Potable, 0 = Not Potable)
- **Missing values:** 1,434 in total (`ph` 491, `Sulfate` 781, `Trihalomethanes` 162)
- **Class distribution:** Not Potable 1,998 (61.0%), Potable 1,278 (39.0%). The data is imbalanced, so accuracy alone is not used.

## 3. Methodology
1. **Load and explore** the data (shape, missing values, class balance, correlations, distributions).
2. **Split** 80:20 into train and test sets with stratification (`random_state=42`).
3. **Preprocess** with a scikit-learn `Pipeline`:
   - Median imputation for missing values
   - Standard scaling
   - Classifier
4. **Prevent data leakage:** `Potability` is never used as an input, and the imputer and scaler are fit on training data only (also inside each cross-validation fold).
5. **Handle imbalance:** `class_weight="balanced"` and evaluation with precision, recall and F1.
6. **Select the model:** 5-fold stratified cross-validation (F1) comparing Logistic Regression and Random Forest, then `GridSearchCV` tuning of the Random Forest.
7. **Evaluate** once on the untouched 20% test set.
8. **Save** the trained pipeline and **predict** new samples with the same preprocessing and feature order.

## 4. Results (test set, 656 samples)

| Metric | Value |
|---|---|
| Accuracy | 0.6540 |
| Precision (Potable) | 0.5681 |
| Recall (Potable) | 0.4727 |
| F1-score (Potable) | 0.5160 |
| ROC-AUC | 0.6630 |

Cross-validation F1: Logistic Regression 0.416, Random Forest 0.539, tuned Random Forest 0.554.
Best parameters: `max_depth=20`, `min_samples_leaf=3`, `n_estimators=400`.

**Confusion matrix** (rows = actual, columns = predicted):

| | Pred. Not Potable | Pred. Potable |
|---|---|---|
| **Actual Not Potable** | 308 | 92 |
| **Actual Potable** | 135 | 121 |

The model is better at identifying non-potable water. Potable recall is about 47%, so roughly half of the truly potable samples are missed. This is typical for this noisy dataset, where features overlap heavily between classes.

## 5. New Sample Prediction

| Feature | Value |
|---|---|
| ph | 7.2 |
| Hardness | 180.0 |
| Solids | 15000.0 |
| Chloramines | 7.0 |
| Sulfate | 330.0 |
| Conductivity | 420.0 |
| Organic Carbon | 12.0 |
| Trihalomethanes | 65.0 |
| Turbidity | 3.5 |

**Output**
```
Predicted Class        : Not Potable
Predicted Class Label  : 0
P(Potable)             : 0.3409
Prediction Confidence  : 65.91%
```

To predict another sample:
```python
from water_quality_prediction import predict_water_quality

predict_water_quality({
    "ph": 7.2, "Hardness": 180.0, "Solids": 15000.0, "Chloramines": 7.0,
    "Sulfate": 330.0, "Conductivity": 420.0, "Organic_carbon": 12.0,
    "Trihalomethanes": 65.0, "Turbidity": 3.5,
})
```

## 6. Project Structure
```
AI Hackathon/
├── water_quality_prediction.py   # full pipeline: EDA, training, evaluation, prediction
├── water_potability.csv          # dataset (download from Kaggle)
├── requirements.txt
├── README.md
└── outputs/
    ├── water_quality_model.joblib
    ├── metrics.txt
    ├── 01_class_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_feature_distributions.png
    ├── 04_confusion_matrix.png
    ├── 05_roc_curve.png
    └── 06_feature_importance.png
```

## 7. How to Run
```bash
pip install -r requirements.txt
python water_quality_prediction.py --data water_potability.csv
```
Everything is reproducible (`random_state=42`). One run trains the model, saves the outputs and prints the new-sample prediction.

## 8. Libraries
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib.

## 9. Limitations and Future Work
- Moderate performance (about 65% accuracy) because of noisy, overlapping features.
- Potable recall is the weak point. Possible improvements: gradient boosting models, decision-threshold tuning, probability calibration, and more data.
- The model predicts the dataset's label and is **not** a substitute for real laboratory testing or safety certification.
