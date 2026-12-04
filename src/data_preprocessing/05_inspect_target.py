import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

STATE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_temporal.csv"
)

COND_FILE = (
    BASE_DIR
    / "data"
    / "raw"
    / "conditions.csv"
)


state = pd.read_csv(STATE_FILE)
conditions = pd.read_csv(COND_FILE)

state["DATE"] = pd.to_datetime(
    state["DATE"],
    utc=True
)

obesity = conditions[
    conditions["DESCRIPTION"]
    == "Body mass index 30+ - obesity (finding)"
].copy()

obesity["START"] = pd.to_datetime(
    obesity["START"],
    utc=True
)

# Only patients present in our 353-patient cohort
patients = state["PATIENT"].unique()

obesity = obesity[
    obesity["PATIENT"].isin(patients)
]

# First recorded obesity event per patient
obesity_first = (
    obesity
    .groupby("PATIENT")["START"]
    .min()
    .reset_index()
    .rename(columns={"START": "obesity_date"})
)

# Attach obesity date to every state
df = state.merge(
    obesity_first,
    on="PATIENT",
    how="left"
)

# Days until obesity
df["days_until_obesity"] = (
    df["obesity_date"] - df["DATE"]
).dt.total_seconds() / (60 * 60 * 24)

print("Patients:", df["PATIENT"].nunique())
print("State records:", len(df))

print("\nDays until obesity:")
print(
    df["days_until_obesity"]
    .describe()
)

print("\nState records BEFORE obesity:")
print(
    (df["days_until_obesity"] > 0).sum()
)

print("\nState records within 365 days before obesity:")
print(
    (
        (df["days_until_obesity"] > 0) &
        (df["days_until_obesity"] <= 365)
    ).sum()
)

print("\nState records more than 365 days before obesity:")
print(
    (df["days_until_obesity"] > 365).sum()
)

print("\nExample:")
print(
    df[
        [
            "PATIENT",
            "DATE",
            "obesity_date",
            "days_until_obesity"
        ]
    ]
    .sort_values(["PATIENT", "DATE"])
    .head(20)
    .to_string(index=False)
)
