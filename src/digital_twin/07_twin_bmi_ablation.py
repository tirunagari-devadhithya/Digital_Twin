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

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_bmi_ablation_results.csv"
)


# ============================================================
# FULL DIGITAL TWIN FEATURES
# ============================================================

ALL_TWIN_FEATURES = [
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


# ============================================================
# REMOVE BMI-DERIVED TWIN FEATURES
# ============================================================

BMI_TWIN_FEATURES = [
    "adaptive_bmi",
    "adaptive_delta_bmi"
]


NON_BMI_TWIN_FEATURES = [
    feature
    for feature in ALL_TWIN_FEATURES
    if feature not in BMI_TWIN_FEATURES
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("DIGITAL TWIN - BMI ABLATION")
print("=" * 70)

print("\nLoading training Twin dataset...")

train = pd.read_csv(TRAIN_FILE)

print(
    f"Training rows: {len(train)}"
)

print(
    f"Training patients: {train['PATIENT'].nunique()}"
)


print("\nLoading test Twin dataset...")

test = pd.read_csv(TEST_FILE)

print(
    f"Test rows: {len(test)}"
)

print(
    f"Test patients: {test['PATIENT'].nunique()}"
)


# ============================================================
# PREPARE DATA
# ============================================================

X_train = train[
    NON_BMI_TWIN_FEATURES
]

y_train = train["target"]

X_test = test[
    NON_BMI_TWIN_FEATURES
]

y_test = test["target"]


# ============================================================
# DISPLAY FEATURES
# ============================================================

print("\nFull Twin features:")

for feature in ALL_TWIN_FEATURES:
    print(
        f" - {feature}"
    )


print("\nRemoved BMI Twin features:")

for feature in BMI_TWIN_FEATURES:
    print(
        f" - {feature}"
    )


print(
    f"\nRemaining Twin features: "
    f"{len(NON_BMI_TWIN_FEATURES)}"
)


# ============================================================
# CLASS WEIGHT
# ============================================================

negative_count = (
    y_train == 0
).sum()

positive_count = (
    y_train == 1
).sum()

scale_pos_weight = (
    negative_count
    / positive_count
)


print(
    f"\nScale positive weight: "
    f"{scale_pos_weight:.3f}"
)


# ============================================================
# TRAIN XGBOOST
# ============================================================

print("\nTraining BMI-ablated Digital Twin XGBoost...")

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
# PREDICTION
# ============================================================

print("Generating predictions...")

y_pred = model.predict(
    X_test
)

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
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BMI-ABLATED DIGITAL TWIN XGBOOST")
print("=" * 70)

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
    "feature": NON_BMI_TWIN_FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("\nRemaining Twin feature importance:")

print(
    importance.to_string(
        index=False
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = pd.DataFrame({
    "model": [
        "BMI-Ablated Digital Twin + XGBoost"
    ],
    "accuracy": [accuracy],
    "precision": [precision],
    "recall": [recall],
    "f1": [f1],
    "auroc": [auroc],
    "auprc": [auprc]
})

results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\nResults saved to:")

print(
    OUTPUT_FILE
)

print("\n" + "=" * 70)
print("DIGITAL TWIN BMI ABLATION COMPLETE")
print("=" * 70)