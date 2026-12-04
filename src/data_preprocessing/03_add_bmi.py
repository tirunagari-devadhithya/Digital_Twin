import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

STATE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state.csv"
)

OBS_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "observations.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_with_bmi.csv"
)


# --------------------------------------------------
# 2. Load patient state
# --------------------------------------------------

print("Loading patient state...")

state = pd.read_csv(STATE_FILE)

state["DATE"] = pd.to_datetime(
    state["DATE"],
    utc=True
)


# --------------------------------------------------
# 3. Load observations
# --------------------------------------------------

print("Loading observations...")

observations = pd.read_csv(OBS_FILE)

observations["DATE"] = pd.to_datetime(
    observations["DATE"],
    utc=True
)


# --------------------------------------------------
# 4. Select BMI observations
# --------------------------------------------------

bmi = observations[
    observations["DESCRIPTION"]
    .str.contains(
        "Body mass index",
        case=False,
        na=False
    )
].copy()

bmi["VALUE"] = pd.to_numeric(
    bmi["VALUE"],
    errors="coerce"
)

bmi = bmi.dropna(
    subset=["VALUE"]
)

bmi = bmi[
    ["PATIENT", "DATE", "VALUE"]
].rename(
    columns={"VALUE": "bmi"}
)

bmi = bmi.sort_values(
    ["PATIENT", "DATE"]
)


# --------------------------------------------------
# 5. Sort state
# --------------------------------------------------

state = state.sort_values(
    ["PATIENT", "DATE"]
)


# --------------------------------------------------
# 6. Add latest available BMI
# --------------------------------------------------

# --------------------------------------------------
# 6. Add latest available BMI
# --------------------------------------------------

# merge_asof requires the time column to be globally sorted
state = state.sort_values(
    ["DATE", "PATIENT"]
).reset_index(drop=True)

bmi = bmi.sort_values(
    ["DATE", "PATIENT"]
).reset_index(drop=True)

state_with_bmi = pd.merge_asof(
    state,
    bmi,
    on="DATE",
    by="PATIENT",
    direction="backward"
)

# Restore chronological patient ordering
state_with_bmi = state_with_bmi.sort_values(
    ["PATIENT", "DATE"]
).reset_index(drop=True)


# --------------------------------------------------
# 7. Save
# --------------------------------------------------

state_with_bmi.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 8. Summary
# --------------------------------------------------

print("\nBMI integration complete!")

print(f"Output: {OUTPUT_FILE}")
print(f"Rows: {len(state_with_bmi):,}")
print(f"Patients: {state_with_bmi['PATIENT'].nunique():,}")

print(
    f"Rows with BMI: "
    f"{state_with_bmi['bmi'].notna().sum():,}"
)

print(
    f"Patients with BMI: "
    f"{state_with_bmi.loc[state_with_bmi['bmi'].notna(), 'PATIENT'].nunique():,}"
)

print("\nSample:")
print(
    state_with_bmi.head(10).to_string(index=False)
)