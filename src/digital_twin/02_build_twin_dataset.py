import pandas as pd
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

TRAIN_INPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_digital_twin_state.csv"
)

TEST_INPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_digital_twin_state.csv"
)

TRAIN_OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_twin_dataset.csv"
)

TEST_OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_twin_dataset.csv"
)


# ============================================================
# DIGITAL TWIN CORE FEATURES
# ============================================================

TWIN_FEATURES = [

    # Adaptive physiological state
    "adaptive_bmi",
    "adaptive_total_cholesterol",
    "adaptive_hdl",
    "adaptive_ldl",
    "adaptive_triglycerides",

    # Adaptive temporal dynamics
    "adaptive_delta_bmi",
    "adaptive_delta_total_cholesterol",
    "adaptive_delta_hdl",
    "adaptive_delta_ldl",
    "adaptive_delta_triglycerides"
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("BUILDING DIGITAL TWIN DATASET")
print("=" * 60)

print("\nLoading training Twin state...")

train = pd.read_csv(TRAIN_INPUT)

print(
    f"Training rows: {len(train)}"
)

print(
    f"Training patients: {train['PATIENT'].nunique()}"
)


print("\nLoading test Twin state...")

test = pd.read_csv(TEST_INPUT)

print(
    f"Test rows: {len(test)}"
)

print(
    f"Test patients: {test['PATIENT'].nunique()}"
)


# ============================================================
# SELECT FEATURES
# ============================================================

columns = [
    "PATIENT",
    "DATE"
] + TWIN_FEATURES + [
    "target"
]


train_twin = train[columns].copy()

test_twin = test[columns].copy()


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION")
print("=" * 60)

print("\nTraining dataset:")

print(
    "Rows:",
    len(train_twin)
)

print(
    "Patients:",
    train_twin["PATIENT"].nunique()
)

print(
    "Positive states:",
    int(train_twin["target"].sum())
)


print("\nTest dataset:")

print(
    "Rows:",
    len(test_twin)
)

print(
    "Patients:",
    test_twin["PATIENT"].nunique()
)

print(
    "Positive states:",
    int(test_twin["target"].sum())
)


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\nMissing values - Train:")

print(
    train_twin[TWIN_FEATURES]
    .isna()
    .sum()
)


print("\nMissing values - Test:")

print(
    test_twin[TWIN_FEATURES]
    .isna()
    .sum()
)


# ============================================================
# CHECK DUPLICATES
# ============================================================

print("\nDuplicate patient/date rows:")

print(
    "Train:",
    train_twin.duplicated(
        ["PATIENT", "DATE"]
    ).sum()
)

print(
    "Test:",
    test_twin.duplicated(
        ["PATIENT", "DATE"]
    ).sum()
)


# ============================================================
# SAVE DATASETS
# ============================================================

train_twin.to_csv(
    TRAIN_OUTPUT,
    index=False
)

test_twin.to_csv(
    TEST_OUTPUT,
    index=False
)


# ============================================================
# DISPLAY FEATURES
# ============================================================

print("\nDigital Twin core features:")

for i, feature in enumerate(
    TWIN_FEATURES,
    start=1
):

    print(
        f"{i:02d}. {feature}"
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("DIGITAL TWIN DATASET CREATED")
print("=" * 60)

print(
    f"\nTrain:\n{TRAIN_OUTPUT}"
)

print(
    f"\nTest:\n{TEST_OUTPUT}"
)