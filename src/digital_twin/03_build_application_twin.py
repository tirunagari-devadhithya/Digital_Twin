import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_dynamic.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "application_digital_twin_state.csv"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(df["DATE"])

df = df.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# --------------------------------------------------
# DIGITAL TWIN PARAMETERS
# --------------------------------------------------

ALPHA = 0.30

measurements = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


# --------------------------------------------------
# BUILD ADAPTIVE PATIENT STATE
# --------------------------------------------------

for feature in measurements:

    adaptive_column = f"adaptive_{feature}"

    df[adaptive_column] = np.nan

    for patient_id, group in df.groupby("PATIENT"):

        previous_state = None

        for index in group.index:

            current_value = df.loc[index, feature]

            if pd.isna(current_value):
                adaptive_value = previous_state

            elif previous_state is None:
                adaptive_value = current_value

            else:
                adaptive_value = (
                    ALPHA * current_value
                    + (1 - ALPHA) * previous_state
                )

            df.loc[index, adaptive_column] = adaptive_value

            previous_state = adaptive_value


# --------------------------------------------------
# ADAPTIVE DELTAS
# --------------------------------------------------

for feature in measurements:

    adaptive_column = f"adaptive_{feature}"
    delta_column = f"adaptive_delta_{feature}"

    df[delta_column] = (
        df.groupby("PATIENT")[adaptive_column]
        .diff()
    )


# --------------------------------------------------
# STATE UPDATE NUMBER
# --------------------------------------------------

df["state_update_number"] = (
    df.groupby("PATIENT")
    .cumcount()
    + 1
)


# --------------------------------------------------
# STATE CONFIDENCE
# --------------------------------------------------

df["state_confidence"] = (
    1 - np.exp(
        -df["state_update_number"] / 5
    )
)


# --------------------------------------------------
# SAVE
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("Application Digital Twin created successfully.")
print()

print("Output:")
print(OUTPUT_FILE)

print()

print("Rows:", len(df))
print("Patients:", df["PATIENT"].nunique())

print()

print(
    "Missing adaptive BMI:",
    df["adaptive_bmi"].isna().sum()
)

print(
    "Missing adaptive cholesterol:",
    df["adaptive_total_cholesterol"].isna().sum()
)

print(
    "Missing adaptive triglycerides:",
    df["adaptive_triglycerides"].isna().sum()
)