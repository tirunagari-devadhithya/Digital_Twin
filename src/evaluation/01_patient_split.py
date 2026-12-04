import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_dataset.csv"
)

TRAIN_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_dataset.csv"
)

TEST_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_dataset.csv"
)


print("Loading model dataset...")

df = pd.read_csv(INPUT_FILE)


# --------------------------------------------------
# Get unique patients
# --------------------------------------------------

patients = df["PATIENT"].unique()

print("\nTotal patients:", len(patients))


# --------------------------------------------------
# Patient-level split
# --------------------------------------------------

train_patients, test_patients = train_test_split(
    patients,
    test_size=0.20,
    random_state=42
)


print("Training patients:", len(train_patients))
print("Testing patients:", len(test_patients))


# --------------------------------------------------
# Create datasets
# --------------------------------------------------

train_df = df[
    df["PATIENT"].isin(train_patients)
].copy()

test_df = df[
    df["PATIENT"].isin(test_patients)
].copy()


# --------------------------------------------------
# Sort by patient/date
# --------------------------------------------------

train_df = (
    train_df
    .sort_values(["PATIENT", "DATE"])
    .reset_index(drop=True)
)

test_df = (
    test_df
    .sort_values(["PATIENT", "DATE"])
    .reset_index(drop=True)
)


# --------------------------------------------------
# Verify patient separation
# --------------------------------------------------

overlap = set(train_df["PATIENT"]) & set(test_df["PATIENT"])


# --------------------------------------------------
# Save
# --------------------------------------------------

train_df.to_csv(
    TRAIN_FILE,
    index=False
)

test_df.to_csv(
    TEST_FILE,
    index=False
)


# --------------------------------------------------
# Validation
# --------------------------------------------------

print("\n==========================================")
print("PATIENT-LEVEL SPLIT")
print("==========================================")

print("\nPatient overlap:", len(overlap))

print("\nTRAIN")
print("------------------------------------------")
print("Patients:", train_df["PATIENT"].nunique())
print("States:", len(train_df))
print(
    "Positive states:",
    (train_df["target"] == 1).sum()
)
print(
    "Negative states:",
    (train_df["target"] == 0).sum()
)
print(
    "Positive patients:",
    train_df.loc[
        train_df["target"] == 1,
        "PATIENT"
    ].nunique()
)


print("\nTEST")
print("------------------------------------------")
print("Patients:", test_df["PATIENT"].nunique())
print("States:", len(test_df))
print(
    "Positive states:",
    (test_df["target"] == 1).sum()
)
print(
    "Negative states:",
    (test_df["target"] == 0).sum()
)
print(
    "Positive patients:",
    test_df.loc[
        test_df["target"] == 1,
        "PATIENT"
    ].nunique()
)


print("\n==========================================")
print("FILES CREATED")
print("==========================================")

print(TRAIN_FILE)
print(TEST_FILE)

print("\n==========================================")
print("DONE")
print("==========================================")