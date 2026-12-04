import pandas as pd
import joblib
import shap

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TEST_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_twin_dataset.csv"
)

MODEL_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_model.joblib"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "shap_patient_explanation.csv"
)

GLOBAL_OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "shap_global_importance.csv"
)


# ============================================================
# FEATURES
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


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("DIGITAL TWIN - SHAP EXPLAINABILITY")
print("=" * 60)

print("\nLoading trained XGBoost model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully.")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test Twin dataset...")

test = pd.read_csv(TEST_FILE)

print(
    f"Test rows: {len(test)}"
)

print(
    f"Test patients: {test['PATIENT'].nunique()}"
)


X_test = test[FEATURES]


# ============================================================
# CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("SHAP explainer created.")


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    X_test
)

print("SHAP values calculated.")


# ============================================================
# HANDLE SHAP OUTPUT
# ============================================================

# For binary XGBoost models, SHAP normally returns:
#
# rows × features
#
# depending on SHAP version.

if isinstance(shap_values, list):

    shap_values = shap_values[1]


# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================

mean_absolute_shap = (
    abs(shap_values)
    .mean(axis=0)
)

global_importance = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": mean_absolute_shap
})

global_importance = (
    global_importance
    .sort_values(
        "mean_absolute_shap",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n" + "=" * 60)
print("GLOBAL SHAP FEATURE IMPORTANCE")
print("=" * 60)

print(
    global_importance.to_string(
        index=False
    )
)


# ============================================================
# SAVE GLOBAL IMPORTANCE
# ============================================================

global_importance.to_csv(
    GLOBAL_OUTPUT,
    index=False
)


# ============================================================
# SELECT PATIENT
# ============================================================

# Select the same patient used in the
# previous what-if experiment.

patient_counts = (
    test.groupby("PATIENT")
    .size()
)

eligible_patients = patient_counts[
    patient_counts >= 3
].index

patient_id = eligible_patients[0]


patient_history = test[
    test["PATIENT"] == patient_id
].copy()

patient_history = (
    patient_history
    .sort_values("DATE")
    .reset_index(drop=True)
)


# Current/latest state
patient_row = patient_history.iloc[-1]

patient_index = patient_history.index[-1]


# Find corresponding row in original test dataframe
matching_indices = test.index[
    test["PATIENT"] == patient_id
]

latest_index = matching_indices[-1]

X_patient = test.loc[
    [latest_index],
    FEATURES
]


# ============================================================
# PATIENT PREDICTION
# ============================================================

probability = model.predict_proba(
    X_patient
)[0, 1]

actual_target = int(
    test.loc[
        latest_index,
        "target"
    ]
)


print("\n" + "=" * 60)
print("PATIENT SHAP EXPLANATION")
print("=" * 60)

print(
    f"\nPatient ID: {patient_id}"
)

print(
    f"Date: {patient_row['DATE']}"
)

print(
    f"Actual target: {actual_target}"
)

print(
    f"Model probability: {probability:.6f}"
)


# ============================================================
# PATIENT SHAP VALUES
# ============================================================

patient_shap = shap_values[
    latest_index
]

patient_explanation = pd.DataFrame({
    "feature": FEATURES,
    "feature_value": X_patient.iloc[0].values,
    "shap_value": patient_shap
})

patient_explanation[
    "absolute_shap"
] = abs(
    patient_explanation["shap_value"]
)

patient_explanation = (
    patient_explanation
    .sort_values(
        "absolute_shap",
        ascending=False
    )
    .reset_index(drop=True)
)


# ============================================================
# DISPLAY PATIENT EXPLANATION
# ============================================================

print("\nFeature contributions:")

print(
    patient_explanation[
        [
            "feature",
            "feature_value",
            "shap_value"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# INTERPRET CONTRIBUTION DIRECTION
# ============================================================

print("\nContribution direction:")

for _, row in patient_explanation.iterrows():

    if row["shap_value"] > 0:

        direction = (
            "increases model output"
        )

    elif row["shap_value"] < 0:

        direction = (
            "decreases model output"
        )

    else:

        direction = (
            "no contribution"
        )

    print(
        f"{row['feature']:35s} "
        f"{row['shap_value']:+.6f} "
        f"-> {direction}"
    )


# ============================================================
# SAVE PATIENT EXPLANATION
# ============================================================

patient_explanation.insert(
    0,
    "patient",
    patient_id
)

patient_explanation.insert(
    1,
    "prediction_probability",
    probability
)

patient_explanation.insert(
    2,
    "actual_target",
    actual_target
)

patient_explanation.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("SHAP EXPLANATION COMPLETE")
print("=" * 60)

print(
    f"\nPatient explanation saved to:\n"
    f"{OUTPUT_FILE}"
)

print(
    f"\nGlobal importance saved to:\n"
    f"{GLOBAL_OUTPUT}"
)