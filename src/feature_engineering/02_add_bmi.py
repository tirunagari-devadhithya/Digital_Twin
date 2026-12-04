import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_features.csv"
)

OBSERVATIONS_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "observations.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "temporal_features_bmi.csv"
)


print("Loading temporal features...")
df = pd.read_csv(INPUT_FILE)

print("Loading observations...")
observations = pd.read_csv(OBSERVATIONS_FILE)


# --------------------------------------------------
# Convert dates
# --------------------------------------------------

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)

observations["DATE"] = pd.to_datetime(
    observations["DATE"],
    utc=True
)


# --------------------------------------------------
# Extract BMI observations
# --------------------------------------------------

print("Extracting BMI observations...")

bmi = observations[
    observations["DESCRIPTION"]
    .str.contains(
        "Body mass index",
        case=False,
        na=False
    )
].copy()


# Convert BMI values to numeric

bmi["VALUE"] = pd.to_numeric(
    bmi["VALUE"],
    errors="coerce"
)

bmi = bmi.dropna(
    subset=["VALUE"]
)


# Keep only required columns

bmi = bmi[
    [
        "PATIENT",
        "DATE",
        "VALUE"
    ]
]


# --------------------------------------------------
# Sort for merge_asof
# --------------------------------------------------

# IMPORTANT:
# pandas merge_asof requires the DATE key
# to be globally sorted.

bmi = (
    bmi
    .sort_values(["DATE", "PATIENT"])
    .reset_index(drop=True)
)

df = (
    df
    .sort_values(["DATE", "PATIENT"])
    .reset_index(drop=True)
)


# --------------------------------------------------
# Temporal BMI alignment
# --------------------------------------------------

print("Aligning BMI with patient states...")

aligned = pd.merge_asof(
    df,
    bmi,
    left_on="DATE",
    right_on="DATE",
    by="PATIENT",
    direction="backward"
)


# Rename BMI column

aligned = aligned.rename(
    columns={
        "VALUE": "bmi"
    }
)


# --------------------------------------------------
# Restore patient/date ordering
# --------------------------------------------------

aligned = (
    aligned
    .sort_values(["PATIENT", "DATE"])
    .reset_index(drop=True)
)


# --------------------------------------------------
# Save result
# --------------------------------------------------

aligned.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# Validation
# --------------------------------------------------

print("\n==========================================")
print("BMI FEATURE CREATED")
print("==========================================")

print("Output:")
print(OUTPUT_FILE)

print("\nRows:", len(aligned))

print(
    "Patients:",
    aligned["PATIENT"].nunique()
)

print(
    "States with BMI:",
    aligned["bmi"].notna().sum()
)

print(
    "States without BMI:",
    aligned["bmi"].isna().sum()
)

print(
    "BMI coverage:",
    round(
        aligned["bmi"].notna().mean() * 100,
        2
    ),
    "%"
)

print(
    "Median BMI:",
    round(aligned["bmi"].median(), 2)
)

print(
    "Minimum BMI:",
    round(aligned["bmi"].min(), 2)
)

print(
    "Maximum BMI:",
    round(aligned["bmi"].max(), 2)
)


print("\nSample:")

print(
    aligned[
        [
            "PATIENT",
            "DATE",
            "total_cholesterol",
            "hdl",
            "ldl",
            "triglycerides",
            "bmi",
            "target"
        ]
    ].head(10)
)

print("\n==========================================")
print("DONE")
print("==========================================")