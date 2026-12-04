import pandas as pd
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

COEFFICIENT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "logistic_coefficients.csv"
)


# ==================================================
# LOAD DATA
# ==================================================

print("Loading training data...")
train_df = pd.read_csv(TRAIN_FILE)

print("Loading testing data...")
test_df = pd.read_csv(TEST_FILE)


# ==================================================
# FEATURE COLUMNS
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
# SEPARATE FEATURES AND TARGET
# ==================================================

X_train = train_df[feature_columns].copy()
y_train = train_df["target"].copy()

X_test = test_df[feature_columns].copy()
y_test = test_df["target"].copy()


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
# FEATURE SCALING
# ==================================================

print("\n==========================================")
print("FEATURE SCALING")
print("==========================================")

print("Scaling features using StandardScaler...")

scaler = StandardScaler()

# IMPORTANT:
# Fit scaler ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Use the same scaler for test data
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed.")


# ==================================================
# LOGISTIC REGRESSION
# ==================================================

print("\n==========================================")
print("LOGISTIC REGRESSION")
print("==========================================")

print("Creating model...")

model = LogisticRegression(
    class_weight="balanced",
    solver="lbfgs",
    max_iter=5000,
    random_state=42
)

print("Training model...")

model.fit(
    X_train_scaled,
    y_train
)

print("Training completed.")


# ==================================================
# PREDICTIONS
# ==================================================

print("\nGenerating predictions...")

y_pred = model.predict(
    X_test_scaled
)

y_probability = model.predict_proba(
    X_test_scaled
)[:, 1]


# ==================================================
# EVALUATION METRICS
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
print("LOGISTIC REGRESSION RESULTS")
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
# LOGISTIC REGRESSION COEFFICIENTS
# ==================================================

print("\n==========================================")
print("LOGISTIC REGRESSION COEFFICIENTS")
print("==========================================")

coefficients = pd.DataFrame({
    "feature": feature_columns,
    "coefficient": model.coef_[0]
})

coefficients["absolute_coefficient"] = (
    coefficients["coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "absolute_coefficient",
    ascending=False
)


print(
    coefficients[
        [
            "feature",
            "coefficient"
        ]
    ].to_string(index=False)
)


# ==================================================
# SAVE COEFFICIENTS
# ==================================================

coefficients.to_csv(
    COEFFICIENT_FILE,
    index=False
)

print("\nCoefficient file:")
print(COEFFICIENT_FILE)


# ==================================================
# FINAL INFORMATION
# ==================================================

print("\n==========================================")
print("BASELINE MODEL COMPLETE")
print("==========================================")

print("Model: Logistic Regression")
print("Features:", len(feature_columns))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n==========================================")
print("DONE")
print("==========================================")