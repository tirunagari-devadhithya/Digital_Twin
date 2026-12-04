import pandas as pd
from pathlib import Path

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
    / "patient_state_rolling.csv"
)

print("Loading dynamic patient states...")

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)

df = (
    df
    .sort_values(["PATIENT", "DATE"])
    .reset_index(drop=True)
)


# --------------------------------------------------
# Variables for longitudinal tracking
# --------------------------------------------------

state_variables = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


# --------------------------------------------------
# Rolling features
# --------------------------------------------------

print("Creating rolling longitudinal features...")

for column in state_variables:

    # Recent 3-state average
    df[f"{column}_rolling_mean_3"] = (
        df
        .groupby("PATIENT")[column]
        .transform(
            lambda x: x.rolling(
                window=3,
                min_periods=1
            ).mean()
        )
    )

    # Recent 3-state variability
    df[f"{column}_rolling_std_3"] = (
        df
        .groupby("PATIENT")[column]
        .transform(
            lambda x: x.rolling(
                window=3,
                min_periods=2
            ).std()
        )
    )


# --------------------------------------------------
# Save
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Validation
# --------------------------------------------------

print("\n==========================================")
print("ROLLING FEATURES CREATED")
print("==========================================")

print("Output:")
print(OUTPUT_FILE)

print("\nRows:", len(df))

print(
    "Patients:",
    df["PATIENT"].nunique()
)

print(
    "Positive states:",
    (df["target"] == 1).sum()
)

print(
    "Negative states:",
    (df["target"] == 0).sum()
)


print("\nNew rolling features:")

for column in state_variables:
    print(
        f" - {column}_rolling_mean_3"
    )
    print(
        f" - {column}_rolling_std_3"
    )


print("\nMissing values in rolling features:")

rolling_columns = [
    column
    for column in df.columns
    if "rolling_" in column
]

print(
    df[rolling_columns].isna().sum()
)


print("\nSample:")

print(
    df[
        [
            "PATIENT",
            "DATE",
            "bmi",
            "bmi_rolling_mean_3",
            "bmi_rolling_std_3",
            "total_cholesterol",
            "total_cholesterol_rolling_mean_3",
            "target"
        ]
    ].head(15)
)


print("\n==========================================")
print("DONE")
print("==========================================")