import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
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
    / "twin_random_forest_results.csv"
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
print("DIGITAL TWIN - RANDOM FOREST")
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
# CREATE X AND Y
# ============================================================

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# ============================================================
# DISPLAY CLASS DISTRIBUTION
# ============================================================

print("\nTraining class distribution:")

print(
    y_train.value_counts()
)


print("\nTest class distribution:")

print(
    y_test.value_counts()
)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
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
print("DIGITAL TWIN RANDOM FOREST RESULTS")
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
    "model": ["Digital Twin + Random Forest"],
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

print(OUTPUT_FILE)

print("\n" + "=" * 60)
print("DIGITAL TWIN RANDOM FOREST COMPLETE")
print("=" * 60)