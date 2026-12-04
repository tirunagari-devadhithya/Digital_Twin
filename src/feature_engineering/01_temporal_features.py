import pandas as pd
from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_cohort.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_features.csv"
)


# ============================================================
# 2. LOAD TEMPORAL COHORT
# ============================================================

print("Loading temporal cohort...")

df = pd.read_csv(INPUT_FILE)


# ============================================================
# 3. CONVERT DATE
# ============================================================

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)


# ============================================================
# 4. SORT PATIENT TIMELINES
# ============================================================

df = df.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# ============================================================
# 5. DEFINE STATE VARIABLES
# ============================================================

state_variables = [
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


# ============================================================
# 6. CREATE PREVIOUS STATE FEATURES
# ============================================================

for column in state_variables:

    previous_column = f"previous_{column}"

    df[previous_column] = (
        df.groupby("PATIENT")[column]
        .shift(1)
    )


# ============================================================
# 7. CREATE DELTA FEATURES
# ============================================================

for column in state_variables:

    previous_column = f"previous_{column}"
    delta_column = f"delta_{column}"

    df[delta_column] = (
        df[column]
        - df[previous_column]
    )


# ============================================================
# 8. CREATE TIME-SINCE-PREVIOUS FEATURE
# ============================================================

df["previous_date"] = (
    df.groupby("PATIENT")["DATE"]
    .shift(1)
)


df["days_since_previous"] = (
    df["DATE"] - df["previous_date"]
).dt.total_seconds() / 86400


# ============================================================
# 9. REMOVE TEMPORARY DATE COLUMN
# ============================================================

df = df.drop(
    columns=["previous_date"]
)


# ============================================================
# 10. DISPLAY COLUMN STRUCTURE
# ============================================================

print("\nColumns created:")

for column in df.columns:
    print(" -", column)


# ============================================================
# 11. SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 12. SUMMARY
# ============================================================

print("\n==========================================")
print("TEMPORAL FEATURES CREATED")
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

print("\nMissing values:")

print(
    df.isnull().sum()
)

print("\nSample temporal states:")

print(
    df[
        [
            "PATIENT",
            "DATE",
            "total_cholesterol",
            "previous_total_cholesterol",
            "delta_total_cholesterol",
            "days_since_previous",
            "target"
        ]
    ].head(15)
)

print("\n==========================================")
print("DONE")
print("==========================================")