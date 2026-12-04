import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

OBS_FILE = RAW_DIR / "observations.csv"
COND_FILE = RAW_DIR / "conditions.csv"

OUTPUT_FILE = PROCESSED_DIR / "obesity_cohort.csv"


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading Synthea data...")

observations = pd.read_csv(OBS_FILE)
conditions = pd.read_csv(COND_FILE)

print(f"Observations loaded: {len(observations):,}")
print(f"Conditions loaded: {len(conditions):,}")


# --------------------------------------------------
# 3. Identify obesity patients
# --------------------------------------------------

OBESITY = "Body mass index 30+ - obesity (finding)"

obesity = conditions[
    conditions["DESCRIPTION"] == OBESITY
].copy()

obesity["START"] = pd.to_datetime(
    obesity["START"],
    utc=True
)

print(f"Patients with obesity condition: {obesity['PATIENT'].nunique():,}")


# --------------------------------------------------
# 4. Select metabolic observations
# --------------------------------------------------

METABOLIC_FEATURES = [
    "Cholesterol [Mass/volume] in Serum or Plasma",
    "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
    "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
    "Triglyceride [Mass/volume] in Serum or Plasma"
]

observations["DATE"] = pd.to_datetime(
    observations["DATE"],
    utc=True
)

metabolic = observations[
    observations["DESCRIPTION"].isin(METABOLIC_FEATURES)
].copy()


# --------------------------------------------------
# 5. Keep only observations BEFORE obesity onset
# --------------------------------------------------

merged = obesity[
    ["PATIENT", "START"]
].merge(
    metabolic[
        ["PATIENT", "DATE", "DESCRIPTION", "VALUE", "UNITS"]
    ],
    on="PATIENT"
)

cohort = merged[
    merged["DATE"] < merged["START"]
].copy()


# --------------------------------------------------
# 6. Convert measurement values to numeric
# --------------------------------------------------

cohort["VALUE"] = pd.to_numeric(
    cohort["VALUE"],
    errors="coerce"
)

cohort = cohort.dropna(
    subset=["VALUE"]
)


# --------------------------------------------------
# 7. Sort chronologically
# --------------------------------------------------

cohort = cohort.sort_values(
    ["PATIENT", "DATE"]
)


# --------------------------------------------------
# 8. Save
# --------------------------------------------------

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

cohort.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\nPreprocessing complete!")

print(f"Output file: {OUTPUT_FILE}")
print(f"Rows: {len(cohort):,}")
print(f"Patients: {cohort['PATIENT'].nunique():,}")

print("\nMeasurements:")
print(
    cohort["DESCRIPTION"]
    .value_counts()
)