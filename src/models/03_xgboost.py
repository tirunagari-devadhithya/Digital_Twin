import pandas as pd
from pathlib import Path

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ==================================================
# PATHS
# ==================================================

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

IMPORTANCE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "xgboost_feature_importance.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("Loading training data...")
train_df = pd.read_csv(TRAIN_FILE)

print("Loading testing data...")
test_df = pd.read_csv(TEST_FILE)


# ==================================================
# FEATURES
# ==================================================

feature_columns = [

    # Current state
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",

    # Previous state
    "previous_bmi",
    "previous_total_cholesterol",
    "previous_hdl",
    "previous_ldl",
    "previous_triglycerides",

    # State changes
    "delta_bmi",
    "delta_total_cholesterol",
    "delta_hdl",
    "delta_ldl",
    "delta_triglycerides",

    # Temporal information
    "days_since_previous",
    "bmi_change_rate",

    # Rolling history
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


# ==================================================
# X / y
# ==================================================

X_train = train_df[feature_columns]
y_train = train_df["target"]

X_test = test_df[feature_columns]
y_test = test_df["target"]


# ==================================================
# DATA SUMMARY
# ==================================================

print("\n==========================================")
print("DATA SUMMARY")
print("==========================================")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training positives:", y_train.sum())
print("Training negatives:", (y_train == 0).sum())

print("Testing positives:", y_test.sum())
print("Testing negatives:", (y_test == 0).sum())


# ==================================================
# CLASS IMBALANCE
# ==================================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nScale positive weight:", round(scale_pos_weight, 4))


# ==================================================
# XGBOOST MODEL
# ==================================================

print("\n==========================================")
print("XGBOOST")
print("==========================================")

print("Creating model...")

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


# ==================================================
# TRAIN
# ==================================================

print("Training model...")

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# ==================================================
# PREDICTIONS
# ==================================================

print("\nGenerating predictions...")

y_probability = model.predict_proba(
    X_test
)[:, 1]

y_pred = (
    y_probability >= 0.5
).astype(int)


# ==================================================
# METRICS
# ==================================================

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

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

pr_auc = average_precision_score(
    y_test,
    y_probability
)


# ==================================================
# RESULTS
# ==================================================

print("\n==========================================")
print("XGBOOST RESULTS")
print("==========================================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"AUROC    : {roc_auc:.4f}")
print(f"AUPRC    : {pr_auc:.4f}")


# ==================================================
# CONFUSION MATRIX
# ==================================================

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)

print("\nFormat:")
print("[[TN  FP]")
print(" [FN  TP]]")


# ==================================================
# CLASSIFICATION REPORT
# ==================================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==================================================
# FEATURE IMPORTANCE
# ==================================================

print("\n==========================================")
print("XGBOOST FEATURE IMPORTANCE")
print("==========================================")

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print(
    importance.to_string(index=False)
)


# ==================================================
# SAVE FEATURE IMPORTANCE
# ==================================================

importance.to_csv(
    IMPORTANCE_FILE,
    index=False
)

print("\nFeature importance file:")
print(IMPORTANCE_FILE)


# ==================================================
# FINAL
# ==================================================

print("\n==========================================")
print("XGBOOST BASELINE COMPLETE")
print("==========================================")

print("Model: XGBoost")
print("Features:", len(feature_columns))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n==========================================")
print("DONE")
print("==========================================")