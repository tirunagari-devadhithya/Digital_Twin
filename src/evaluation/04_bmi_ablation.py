import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_preprocessed.csv"
)

TEST_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_preprocessed.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "bmi_ablation_results.csv"
)


# ============================================================
# ALL ORIGINAL FEATURES
# ============================================================

ALL_FEATURES = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",

    "previous_bmi",
    "previous_total_cholesterol",
    "previous_hdl",
    "previous_ldl",
    "previous_triglycerides",

    "delta_bmi",
    "delta_total_cholesterol",
    "delta_hdl",
    "delta_ldl",
    "delta_triglycerides",

    "days_since_previous",
    "bmi_change_rate",

    "bmi_rolling_mean_3",
    "bmi_rolling_std_3",

    "total_cholesterol_rolling_mean_3",
    "total_cholesterol_rolling_std_3",

    "hdl_rolling_mean_3",
    "hdl_rolling_std_3",

    "ldl_rolling_mean_3",
    "ldl_rolling_std_3",

    "triglycerides_rolling_mean_3",
    "triglycerides_rolling_std_3"
]


# ============================================================
# BMI-DERIVED FEATURES TO REMOVE
# ============================================================

BMI_FEATURES = [
    "bmi",
    "previous_bmi",
    "delta_bmi",
    "bmi_change_rate",
    "bmi_rolling_mean_3",
    "bmi_rolling_std_3"
]


NON_BMI_FEATURES = [
    feature
    for feature in ALL_FEATURES
    if feature not in BMI_FEATURES
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("BMI ABLATION EXPERIMENT")
print("=" * 70)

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
# TARGET
# ============================================================

y_train = train["target"]
y_test = test["target"]


# ============================================================
# DISPLAY FEATURE COUNTS
# ============================================================

print("\nFeature counts:")

print(
    f"Full feature set     : {len(ALL_FEATURES)}"
)

print(
    f"BMI-derived features : {len(BMI_FEATURES)}"
)

print(
    f"Non-BMI features     : {len(NON_BMI_FEATURES)}"
)


print("\nBMI features removed:")

for feature in BMI_FEATURES:
    print(
        f" - {feature}"
    )


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    model_name
):

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auroc = roc_auc_score(
        y_test,
        probabilities
    )

    auprc = average_precision_score(
        y_test,
        probabilities
    )

    cm = confusion_matrix(
        y_test,
        predictions
    )

    print("\n" + "-" * 70)
    print(model_name)
    print("-" * 70)

    print(
        f"Accuracy  : {accuracy:.4f}"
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

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "auprc": auprc
    }


# ============================================================
# PREPARE NON-BMI DATA
# ============================================================

X_train_non_bmi = train[
    NON_BMI_FEATURES
].copy()

X_test_non_bmi = test[
    NON_BMI_FEATURES
].copy()


# ============================================================
# SCALE FOR LOGISTIC REGRESSION
# ============================================================

print("\nScaling non-BMI features for Logistic Regression...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train_non_bmi
)

X_test_scaled = scaler.transform(
    X_test_non_bmi
)


# ============================================================
# RESULT STORAGE
# ============================================================

results = []


# ============================================================
# 1. LOGISTIC REGRESSION
# ============================================================

print("\n" + "=" * 70)
print("1. BMI-ABLATION LOGISTIC REGRESSION")
print("=" * 70)

logistic_model = LogisticRegression(
    class_weight="balanced",
    solver="lbfgs",
    max_iter=5000,
    random_state=42
)

result = evaluate_model(
    logistic_model,
    X_train_scaled,
    y_train,
    X_test_scaled,
    y_test,
    "BMI-Ablated Logistic Regression"
)

results.append(result)


# ============================================================
# 2. RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("2. BMI-ABLATION RANDOM FOREST")
print("=" * 70)

rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

result = evaluate_model(
    rf_model,
    X_train_non_bmi,
    y_train,
    X_test_non_bmi,
    y_test,
    "BMI-Ablated Random Forest"
)

results.append(result)


# ============================================================
# 3. XGBOOST
# ============================================================

print("\n" + "=" * 70)
print("3. BMI-ABLATION XGBOOST")
print("=" * 70)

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

xgb_model = XGBClassifier(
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

result = evaluate_model(
    xgb_model,
    X_train_non_bmi,
    y_train,
    X_test_non_bmi,
    y_test,
    "BMI-Ablated XGBoost"
)

results.append(result)


# ============================================================
# CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BMI ABLATION RESULTS")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# COMPARISON WITH ORIGINAL MODELS
# ============================================================

print("\n" + "=" * 70)
print("BMI ABLATION COMPLETE")
print("=" * 70)

print(
    "\nResults saved to:"
)

print(
    OUTPUT_FILE
)

print(
    "\nThe experiment removes all six BMI-derived features"
)

print(
    "while keeping the same patient-level train/test split."
)

print("\n" + "=" * 70)