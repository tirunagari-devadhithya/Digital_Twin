import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_features_bmi.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_dynamic.csv"
)


print("Loading BMI-enhanced temporal features...")

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)


# --------------------------------------------------
# Sort patient history chronologically
# --------------------------------------------------

df = (
    df
    .sort_values(["PATIENT", "DATE"])
    .reset_index(drop=True)
)


# --------------------------------------------------
# BMI dynamics
# --------------------------------------------------

print("Creating BMI dynamics...")

df["previous_bmi"] = (
    df.groupby("PATIENT")["bmi"]
    .shift(1)
)


df["delta_bmi"] = (
    df["bmi"] - df["previous_bmi"]
)


# --------------------------------------------------
# BMI change rate
# --------------------------------------------------

df["bmi_change_rate"] = (
    df["delta_bmi"] /
    df["days_since_previous"]
)


# Avoid infinite values

df["bmi_change_rate"] = (
    df["bmi_change_rate"]
    .replace([float("inf"), float("-inf")], pd.NA)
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
print("STATE DYNAMICS CREATED")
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


print("\nNew features:")

print(
    " - previous_bmi"
)

print(
    " - delta_bmi"
)

print(
    " - bmi_change_rate"
)


print("\nMissing values:")

print(
    df[
        [
            "previous_bmi",
            "delta_bmi",
            "bmi_change_rate"
        ]
    ].isna().sum()
)


print("\nBMI dynamics statistics:")

print(
    df[
        [
            "bmi",
            "previous_bmi",
            "delta_bmi",
            "bmi_change_rate"
        ]
    ].describe()
)


print("\nSample:")

print(
    df[
        [
            "PATIENT",
            "DATE",
            "bmi",
            "previous_bmi",
            "delta_bmi",
            "days_since_previous",
            "bmi_change_rate",
            "target"
        ]
    ].head(15)
)


print("\n==========================================")
print("DONE")
print("==========================================")