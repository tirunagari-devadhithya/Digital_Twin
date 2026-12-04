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
    / "obesity_cohort.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state.csv"
)


# --------------------------------------------------
# 2. Load cohort
# --------------------------------------------------

print("Loading obesity cohort...")

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(df["DATE"], utc=True)

print(f"Rows loaded: {len(df):,}")
print(f"Patients: {df['PATIENT'].nunique():,}")


# --------------------------------------------------
# 3. Convert measurements into columns
# --------------------------------------------------

state = df.pivot_table(
    index=["PATIENT", "DATE"],
    columns="DESCRIPTION",
    values="VALUE",
    aggfunc="mean"
).reset_index()


# --------------------------------------------------
# 4. Rename clinical variables
# --------------------------------------------------

state = state.rename(columns={
    "Cholesterol [Mass/volume] in Serum or Plasma":
        "total_cholesterol",

    "Cholesterol in HDL [Mass/volume] in Serum or Plasma":
        "hdl",

    "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay":
        "ldl",

    "Triglyceride [Mass/volume] in Serum or Plasma":
        "triglycerides"
})


# --------------------------------------------------
# 5. Sort chronologically
# --------------------------------------------------

state = state.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# --------------------------------------------------
# 6. Save
# --------------------------------------------------

state.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 7. Display summary
# --------------------------------------------------

print("\nPatient state created!")

print(f"Output: {OUTPUT_FILE}")
print(f"Rows: {len(state):,}")
print(f"Patients: {state['PATIENT'].nunique():,}")

print("\nColumns:")
print(state.columns.tolist())

print("\nFirst records:")
print(state.head(10).to_string(index=False))