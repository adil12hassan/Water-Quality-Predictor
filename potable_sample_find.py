# find_potable_sample.py  (same folder as water_quality_prediction.py)
import joblib
from sklearn.model_selection import train_test_split
from water_quality_prediction import (
    load_data,
    FEATURES,
    TARGET,
    RANDOM_STATE,
    MODEL_PATH,
    predict_water_quality,
)

df = load_data("water_potability.csv")
X, y = df[FEATURES], df[TARGET]
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

model = joblib.load(MODEL_PATH)
test = X_test.copy()
test["actual"] = y_test
test["p_potable"] = model.predict_proba(X_test)[:, 1]

# test rows that are truly potable, have no missing values, and score highest
best = (
    test[(test["actual"] == 1) & test[FEATURES].notna().all(axis=1)]
    .sort_values("p_potable", ascending=False)
    .head(5)
)
print(best.round(3).to_string())

sample = best.iloc[0][FEATURES].to_dict()
print("\nSample to use:\n", sample)
predict_water_quality(sample)
