import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = BASE_DIR / "data" / "processed" / "train_preprocessed.csv"
TEST_FILE = BASE_DIR / "data" / "processed" / "test_preprocessed.csv"

TRAIN_OUTPUT = BASE_DIR / "data" / "processed" / "train_digital_twin_state.csv"
TEST_OUTPUT = BASE_DIR / "data" / "processed" / "test_digital_twin_state.csv"

ALPHA = 0.30


# ============================================================
# DIGITAL TWIN STATE FEATURES
# ============================================================

STATE_FEATURES = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]

DELTA_FEATURES = [
    "delta_bmi",
    "delta_total_cholesterol",
    "delta_hdl",
    "delta_ldl",
    "delta_triglycerides"
]


# ============================================================
# BUILD ADAPTIVE PATIENT STATE
# ============================================================

def build_adaptive_state(df, alpha=0.30):

    df = df.copy()

    required_columns = (
        ["PATIENT", "DATE", "target"]
        + STATE_FEATURES
        + DELTA_FEATURES
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["DATE"] = pd.to_datetime(
        df["DATE"],
        errors="coerce",
        utc=True
    )

    df = df.dropna(
        subset=["PATIENT", "DATE"]
    ).copy()

    df = df.sort_values(
        ["PATIENT", "DATE"]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Ensure numeric values
    # --------------------------------------------------------

    for feature in STATE_FEATURES + DELTA_FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    # First observation has no previous measurement.
    # Match the preprocessed training data convention.
    df[DELTA_FEATURES] = df[DELTA_FEATURES].fillna(0.0)

    # --------------------------------------------------------
    # Create adaptive columns
    # --------------------------------------------------------

    adaptive_columns = [
        f"adaptive_{feature}"
        for feature in STATE_FEATURES
    ]

    adaptive_delta_columns = [
        f"adaptive_{feature}"
        for feature in DELTA_FEATURES
    ]

    for column in adaptive_columns + adaptive_delta_columns:
        df[column] = np.nan

    df["state_update_number"] = 0
    df["state_confidence"] = 0.0

    result = []

    # ========================================================
    # PROCESS EACH PATIENT
    # ========================================================

    for patient_id, patient_df in df.groupby(
        "PATIENT",
        sort=False
    ):

        patient_df = patient_df.copy()

        previous_state = {}
        previous_delta_state = {}

        update_number = 0

        for index, row in patient_df.iterrows():

            update_number += 1

            # =================================================
            # UPDATE PHYSIOLOGICAL STATE
            # =================================================

            for feature in STATE_FEATURES:

                current_value = row[feature]

                adaptive_name = f"adaptive_{feature}"

                if pd.isna(current_value):

                    adaptive_value = (
                        previous_state.get(feature, np.nan)
                    )

                elif feature not in previous_state:

                    adaptive_value = float(current_value)

                else:

                    adaptive_value = (
                        alpha * float(current_value)
                        + (1 - alpha) * previous_state[feature]
                    )

                patient_df.at[
                    index,
                    adaptive_name
                ] = adaptive_value

                previous_state[feature] = adaptive_value

            # =================================================
            # UPDATE CHANGE / MOMENTUM STATE
            # =================================================

            for feature in DELTA_FEATURES:

                current_delta = row[feature]

                adaptive_name = f"adaptive_{feature}"

                if pd.isna(current_delta):

                    adaptive_delta = (
                        previous_delta_state.get(feature, np.nan)
                    )

                elif feature not in previous_delta_state:

                    adaptive_delta = float(current_delta)

                else:

                    adaptive_delta = (
                        alpha * float(current_delta)
                        + (1 - alpha) * previous_delta_state[feature]
                    )

                patient_df.at[
                    index,
                    adaptive_name
                ] = adaptive_delta

                previous_delta_state[feature] = adaptive_delta

            # =================================================
            # STATE UPDATE NUMBER
            # =================================================

            patient_df.at[
                index,
                "state_update_number"
            ] = update_number

            # =================================================
            # STATE CONFIDENCE
            # =================================================

            confidence = 1 - np.exp(
                -update_number / 5
            )

            patient_df.at[
                index,
                "state_confidence"
            ] = confidence

            result.append(
                patient_df.loc[index]
            )

    # ========================================================
    # RECONSTRUCT DATAFRAME
    # ========================================================

    result = pd.DataFrame(result)

    result = result.sort_values(
        ["PATIENT", "DATE"]
    ).reset_index(drop=True)

    return result


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("ADAPTIVE DIGITAL TWIN STATE")
print("=" * 60)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading training data...")

train = pd.read_csv(TRAIN_FILE)

print(f"Training rows: {len(train)}")
print(f"Training patients: {train['PATIENT'].nunique()}")


# ============================================================
# BUILD TRAINING STATE
# ============================================================

print("\nBuilding adaptive state for training patients...")

train_twin = build_adaptive_state(
    train,
    alpha=ALPHA
)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

test = pd.read_csv(TEST_FILE)

print(f"Test rows: {len(test)}")
print(f"Test patients: {test['PATIENT'].nunique()}")


# ============================================================
# BUILD TEST STATE
# ============================================================

print("\nBuilding adaptive state for test patients...")

test_twin = build_adaptive_state(
    test,
    alpha=ALPHA
)


# ============================================================
# SAVE OUTPUT
# ============================================================

train_twin.to_csv(
    TRAIN_OUTPUT,
    index=False
)

test_twin.to_csv(
    TEST_OUTPUT,
    index=False
)


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION")
print("=" * 60)

for name, dataset in [
    ("TRAIN", train_twin),
    ("TEST", test_twin)
]:

    print(f"\n{name}:")

    print("Rows:", len(dataset))
    print("Patients:", dataset["PATIENT"].nunique())
    print("Positive states:", int(dataset["target"].sum()))


# ============================================================
# DIGITAL TWIN FEATURES
# ============================================================

twin_features = [
    f"adaptive_{feature}"
    for feature in STATE_FEATURES + DELTA_FEATURES
] + [
    "state_update_number",
    "state_confidence"
]


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\nMissing values in Twin features:")

print(
    train_twin[twin_features].isna().sum()
)


# ============================================================
# DISPLAY SAMPLE
# ============================================================

print("\nSample Digital Twin states:")

display_columns = [
    "PATIENT",
    "DATE",
    "bmi",
    "adaptive_bmi",
    "total_cholesterol",
    "adaptive_total_cholesterol",
    "delta_bmi",
    "adaptive_delta_bmi",
    "state_update_number",
    "state_confidence",
    "target"
]

print(
    train_twin[display_columns]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("DIGITAL TWIN STATE CREATED SUCCESSFULLY")
print("=" * 60)

print(f"\nTrain output:\n{TRAIN_OUTPUT}")
print(f"\nTest output:\n{TEST_OUTPUT}")