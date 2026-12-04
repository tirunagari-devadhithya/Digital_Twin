import pandas as pd
import joblib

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
    / "what_if_simulation_results.csv"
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
print("DIGITAL TWIN - WHAT-IF SIMULATION")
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


# ============================================================
# SELECT A PATIENT
# ============================================================

# Select the first test patient with
# at least 3 longitudinal states.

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

patient_history = patient_history.sort_values(
    "DATE"
).reset_index(drop=True)


# ============================================================
# SELECT CURRENT STATE
# ============================================================

current_state = patient_history.iloc[-1].copy()

X_current = pd.DataFrame(
    [current_state[FEATURES].values],
    columns=FEATURES
)


# ============================================================
# BASELINE PREDICTION
# ============================================================

baseline_probability = model.predict_proba(
    X_current
)[0, 1]


print("\n" + "=" * 60)
print("SELECTED PATIENT")
print("=" * 60)

print(
    f"\nPatient ID: {patient_id}"
)

print(
    f"Number of historical states: "
    f"{len(patient_history)}"
)

print(
    f"Current date: {current_state['DATE']}"
)

print(
    f"Current target: {int(current_state['target'])}"
)

print(
    f"\nBaseline model probability: "
    f"{baseline_probability:.4f}"
)


# ============================================================
# DISPLAY CURRENT STATE
# ============================================================

print("\nCurrent Digital Twin state:")

for feature in FEATURES:

    print(
        f"{feature:35s}: "
        f"{float(current_state[feature]):.4f}"
    )


# ============================================================
# WHAT-IF FUNCTION
# ============================================================

def calculate_scenario(
    name,
    feature,
    multiplier
):

    scenario = X_current.copy()

    original_value = float(
        scenario.loc[0, feature]
    )

    new_value = (
        original_value
        * multiplier
    )

    scenario.loc[0, feature] = new_value

    probability = model.predict_proba(
        scenario
    )[0, 1]

    change = (
        probability
        - baseline_probability
    )

    return {
        "patient": patient_id,
        "scenario": name,
        "feature_changed": feature,
        "original_value": original_value,
        "scenario_value": new_value,
        "baseline_probability": baseline_probability,
        "scenario_probability": probability,
        "probability_change": change
    }


# ============================================================
# RUN WHAT-IF SCENARIOS
# ============================================================

scenarios = []


# ------------------------------------------------------------
# BMI scenarios
# ------------------------------------------------------------

scenarios.append(
    calculate_scenario(
        "BMI +5%",
        "adaptive_bmi",
        1.05
    )
)

scenarios.append(
    calculate_scenario(
        "BMI -5%",
        "adaptive_bmi",
        0.95
    )
)


# ------------------------------------------------------------
# Total cholesterol scenarios
# ------------------------------------------------------------

scenarios.append(
    calculate_scenario(
        "Total cholesterol +10%",
        "adaptive_total_cholesterol",
        1.10
    )
)

scenarios.append(
    calculate_scenario(
        "Total cholesterol -10%",
        "adaptive_total_cholesterol",
        0.90
    )
)


# ------------------------------------------------------------
# Triglyceride scenarios
# ------------------------------------------------------------

scenarios.append(
    calculate_scenario(
        "Triglycerides +10%",
        "adaptive_triglycerides",
        1.10
    )
)

scenarios.append(
    calculate_scenario(
        "Triglycerides -10%",
        "adaptive_triglycerides",
        0.90
    )
)


# ============================================================
# CREATE RESULTS
# ============================================================

results = pd.DataFrame(
    scenarios
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("WHAT-IF SIMULATION RESULTS")
print("=" * 60)

display_columns = [
    "scenario",
    "feature_changed",
    "original_value",
    "scenario_value",
    "baseline_probability",
    "scenario_probability",
    "probability_change"
]

print(
    results[
        display_columns
    ].to_string(index=False)
)


# ============================================================
# SAVE RESULTS
# ============================================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nResults saved to:\n{OUTPUT_FILE}"
)


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 60)
print("WHAT-IF DIGITAL TWIN SIMULATION COMPLETE")
print("=" * 60)