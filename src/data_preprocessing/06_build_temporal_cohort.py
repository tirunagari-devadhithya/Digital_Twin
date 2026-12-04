import pandas as pd
from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

OBSERVATIONS_FILE = BASE_DIR / "data" / "raw" / "observations.csv"
CONDITIONS_FILE = BASE_DIR / "data" / "raw" / "conditions.csv"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "temporal_cohort.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading observations...")
observations = pd.read_csv(OBSERVATIONS_FILE)

print("Loading conditions...")
conditions = pd.read_csv(CONDITIONS_FILE)


# ============================================================
# 3. SELECT METABOLIC VARIABLES
# ============================================================

metabolic_variables = {
    "Cholesterol [Mass/volume] in Serum or Plasma":
        "total_cholesterol",

    "Cholesterol in HDL [Mass/volume] in Serum or Plasma":
        "hdl",

    "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay":
        "ldl",

    "Triglyceride [Mass/volume] in Serum or Plasma":
        "triglycerides"
}


# Keep only required observations
metabolic = observations[
    observations["DESCRIPTION"].isin(metabolic_variables.keys())
].copy()


# Rename variables
metabolic["VARIABLE"] = metabolic["DESCRIPTION"].map(
    metabolic_variables
)


# ============================================================
# 4. CONVERT DATES
# ============================================================

# utc=True prevents the timezone mismatch we encountered earlier
metabolic["DATE"] = pd.to_datetime(
    metabolic["DATE"],
    utc=True
)

conditions["START"] = pd.to_datetime(
    conditions["START"],
    utc=True
)


# ============================================================
# 5. CONVERT VALUES TO NUMERIC
# ============================================================

metabolic["VALUE"] = pd.to_numeric(
    metabolic["VALUE"],
    errors="coerce"
)

# Remove observations whose value could not be converted
metabolic = metabolic.dropna(
    subset=["VALUE"]
)


# ============================================================
# 6. CREATE ONE STATE PER PATIENT PER DATE
# ============================================================

# If the same patient has multiple measurements of the same
# variable on the same date, use the mean.

daily_state = (
    metabolic
    .groupby(
        ["PATIENT", "DATE", "VARIABLE"],
        as_index=False
    )["VALUE"]
    .mean()
)


# Convert long format → wide format

state = (
    daily_state
    .pivot(
        index=["PATIENT", "DATE"],
        columns="VARIABLE",
        values="VALUE"
    )
    .reset_index()
)


# Remove the column-name index created by pivot
state.columns.name = None


# ============================================================
# 7. SORT CHRONOLOGICALLY
# ============================================================

state = state.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# ============================================================
# 8. FIND FIRST OBESITY DATE FOR EACH PATIENT
# ============================================================

OBESITY_DESCRIPTION = (
    "Body mass index 30+ - obesity (finding)"
)

obesity = conditions[
    conditions["DESCRIPTION"] == OBESITY_DESCRIPTION
].copy()


first_obesity = (
    obesity
    .groupby("PATIENT")["START"]
    .min()
    .reset_index()
    .rename(
        columns={"START": "obesity_date"}
    )
)


# ============================================================
# 9. ATTACH OBESITY DATE TO PATIENT STATES
# ============================================================

state = state.merge(
    first_obesity,
    on="PATIENT",
    how="left"
)


# ============================================================
# 10. CALCULATE DAYS UNTIL OBESITY
# ============================================================

state["days_to_obesity"] = (
    state["obesity_date"] - state["DATE"]
).dt.total_seconds() / 86400


# ============================================================
# 11. CREATE TARGET
# ============================================================

# target = 1:
# obesity occurs within the next 365 days
#
# target = 0:
# obesity does not occur within the next 365 days
#
# For patients with no recorded obesity, target = 0.

state["target"] = (
    state["days_to_obesity"].between(
        0,
        365,
        inclusive="both"
    )
).astype(int)


# ============================================================
# 12. REMOVE STATES AFTER OBESITY
# ============================================================

# Once the obesity event has already happened,
# those states cannot be used to predict the event.

state = state[
    state["days_to_obesity"].isna()
    |
    (state["days_to_obesity"] >= 0)
].copy()


# ============================================================
# 13. REMOVE INTERNAL TARGET-CALCULATION COLUMNS
# ============================================================

# We don't want obesity_date or days_to_obesity
# to become model features.

state = state.drop(
    columns=[
        "obesity_date",
        "days_to_obesity"
    ]
)


# ============================================================
# 14. FINAL COLUMN ORDER
# ============================================================

columns = [
    "PATIENT",
    "DATE",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",
    "target"
]

state = state[columns]


# ============================================================
# 15. SAVE DATASET
# ============================================================

state.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 16. DISPLAY SUMMARY
# ============================================================

print("\n==========================================")
print("TEMPORAL COHORT CREATED")
print("==========================================")

print("Output file:")
print(OUTPUT_FILE)

print("\nTotal states:", len(state))

print(
    "Unique patients:",
    state["PATIENT"].nunique()
)

print(
    "Positive states:",
    (state["target"] == 1).sum()
)

print(
    "Negative states:",
    (state["target"] == 0).sum()
)

print("\nTarget distribution:")
print(state["target"].value_counts())

print("\nMissing values:")
print(state.isnull().sum())

print("\nFirst 10 rows:")
print(state.head(10))

print("\n==========================================")
print("DONE")
print("==========================================")