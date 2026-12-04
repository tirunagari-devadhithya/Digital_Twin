import pandas as pd
import joblib

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_twin_dataset.csv"
)

TEST_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_twin_dataset.csv"
)

RESULT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_results.csv"
)

MODEL_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_model.joblib"
)

FEATURE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_features.txt"
)


# ============================================================
# DIGITAL TWIN FEATURES
# ============================================================

FEATURES = [
    "adaptive_bmi",
    "adaptive_total_cholesterol",
    "adaptive_hdl",
    "adaptive_ldl",
    "adaptive_triglycerides",
    "adaptive_delta_bmi",
    "adaptive_delta_total_cholesterol",
    "adaptive_delta_hdl",
    "adaptive_delta_ldl",
    "adaptive_delta_triglycerides"
]

TARGET = "target"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("DIGITAL TWIN - XGBOOST")
print("=" * 60)

print("\nLoading training data...")

train = pd.read_csv(TRAIN_FILE)

print(
    f"Training rows: {len(train)}"
)

print(
    f"Training patients: {train['PATIENT'].nunique()}"
)


print("\nLoading test data...")

test = pd.read_csv(TEST_FILE)

print(
    f"Test rows: {len(test)}"
)

print(
    f"Test patients: {test['PATIENT'].nunique()}"
)


# ============================================================
# CREATE TRAIN / TEST MATRICES
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# CLASS IMBALANCE
# ============================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = (
    negative_count / positive_count
)

print("\nClass distribution:")

print(
    f"Negative: {negative_count}"
)

print(
    f"Positive: {positive_count}"
)

print(
    f"Scale positive weight: {scale_pos_weight:.3f}"
)


# ============================================================
# TRAIN XGBOOST
# ============================================================

print("\nTraining XGBoost...")

model = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)


# ============================================================
# SAVE TRAINED MODEL
# ============================================================

print("\nSaving trained Digital Twin XGBoost model...")

joblib.dump(
    model,
    MODEL_FILE
)

print(
    f"Model saved to:\n{MODEL_FILE}"
)


# ============================================================
# SAVE FEATURE ORDER
# ============================================================

with open(
    FEATURE_FILE,
    "w",
    encoding="utf-8"
) as file:

    for feature in FEATURES:
        file.write(feature + "\n")


print(
    f"Feature list saved to:\n{FEATURE_FILE}"
)


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

auroc = roc_auc_score(
    y_test,
    y_probability
)

auprc = average_precision_score(
    y_test,
    y_probability
)

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("DIGITAL TWIN XGBOOST RESULTS")
print("=" * 60)

print(
    f"\nAccuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"AUROC     : {auroc:.4f}"
)

print(
    f"AUPRC     : {auprc:.4f}"
)


print("\nConfusion Matrix:")

print(cm)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nDigital Twin Feature Importance:")

print(
    importance.to_string(index=False)
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "model": ["Digital Twin + XGBoost"],
    "accuracy": [accuracy],
    "precision": [precision],
    "recall": [recall],
    "f1": [f1],
    "auroc": [auroc],
    "auprc": [auprc]
})

results.to_csv(
    RESULT_FILE,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\nResults saved to:")

print(RESULT_FILE)

print("\n" + "=" * 60)
print("DIGITAL TWIN XGBOOST COMPLETE")
print("=" * 60)