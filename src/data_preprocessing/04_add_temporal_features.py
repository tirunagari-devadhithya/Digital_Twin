import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_with_bmi.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_temporal.csv"
)


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading patient state...")

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)

df = df.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# --------------------------------------------------
# 3. Clinical variables
# --------------------------------------------------

features = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


# --------------------------------------------------
# 4. Previous values
# --------------------------------------------------

for feature in features:

    df[f"prev_{feature}"] = (
        df.groupby("PATIENT")[feature]
        .shift(1)
    )


# --------------------------------------------------
# 5. Changes from previous observation
# --------------------------------------------------

for feature in features:

    df[f"delta_{feature}"] = (
        df[feature] - df[f"prev_{feature}"]
    )


# --------------------------------------------------
# 6. Time since previous observation
# --------------------------------------------------

df["prev_date"] = (
    df.groupby("PATIENT")["DATE"]
    .shift(1)
)

df["days_since_previous"] = (
    df["DATE"] - df["prev_date"]
).dt.total_seconds() / (60 * 60 * 24)


# --------------------------------------------------
# 7. Remove helper column
# --------------------------------------------------

df = df.drop(
    columns=["prev_date"]
)


# --------------------------------------------------
# 8. Save
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\nTemporal features created!")

print(f"Output: {OUTPUT_FILE}")
print(f"Rows: {len(df):,}")
print(f"Patients: {df['PATIENT'].nunique():,}")

print("\nNew columns:")

for column in df.columns:
    print(column)

print("\nSample:")
print(
    df.head(10).to_string(index=False)
)