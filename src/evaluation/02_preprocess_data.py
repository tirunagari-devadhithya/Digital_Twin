import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer


BASE_DIR = Path(__file__).resolve().parents[2]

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

TRAIN_OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_preprocessed.csv"
)

TEST_OUTPUT = (
    BASE_DIR
    / "data"
    / "processed"
    / "test_preprocessed.csv"
)


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

print("Loading training dataset...")
train_df = pd.read_csv(TRAIN_FILE)

print("Loading testing dataset...")
test_df = pd.read_csv(TEST_FILE)


# --------------------------------------------------
# Define model features
# --------------------------------------------------

feature_columns = [

    # Current state
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",

    # Previous state
    "previous_bmi",
    "previous_total_cholesterol",
    "previous_hdl",
    "previous_ldl",
    "previous_triglycerides",

    # State changes
    "delta_bmi",
    "delta_total_cholesterol",
    "delta_hdl",
    "delta_ldl",
    "delta_triglycerides",

    # Temporal information
    "days_since_previous",
    "bmi_change_rate",

    # Rolling history
    "bmi_rolling_mean_3",
    "bmi_rolling_std_3",

    "total_cholesterol_rolling_mean_3",
    "total_cholesterol_rolling_std_3",

    "hdl_rolling_mean_3",
    "hdl_rolling_std_3",

    "ldl_rolling_mean_3",
    "ldl_rolling_std_3",

    "triglycerides_rolling_mean_3",
    "triglycerides_rolling_std_3"
]


# --------------------------------------------------
# Separate X and y
# --------------------------------------------------

X_train = train_df[feature_columns].copy()
y_train = train_df["target"].copy()

X_test = test_df[feature_columns].copy()
y_test = test_df["target"].copy()


# --------------------------------------------------
# Check missing values before imputation
# --------------------------------------------------

print("\n==========================================")
print("MISSING VALUES BEFORE IMPUTATION")
print("==========================================")

train_missing = X_train.isna().sum()
test_missing = X_test.isna().sum()

print("\nTRAIN:")
print(
    train_missing[train_missing > 0]
)

print("\nTEST:")
print(
    test_missing[test_missing > 0]
)


# --------------------------------------------------
# Create imputer
# --------------------------------------------------

print("\nCreating median imputer...")

imputer = SimpleImputer(
    strategy="median"
)


# --------------------------------------------------
# IMPORTANT:
# Fit ONLY on training data
# --------------------------------------------------

print("Fitting imputer on TRAINING data only...")

X_train_imputed = imputer.fit_transform(
    X_train
)


# --------------------------------------------------
# Transform test using training medians
# --------------------------------------------------

print("Transforming TEST data...")

X_test_imputed = imputer.transform(
    X_test
)


# --------------------------------------------------
# Convert back to DataFrames
# --------------------------------------------------

X_train_imputed = pd.DataFrame(
    X_train_imputed,
    columns=feature_columns
)

X_test_imputed = pd.DataFrame(
    X_test_imputed,
    columns=feature_columns
)


# --------------------------------------------------
# Restore IDs and target
# --------------------------------------------------

train_processed = pd.concat(
    [
        train_df[
            [
                "PATIENT",
                "DATE"
            ]
        ].reset_index(drop=True),

        X_train_imputed,

        y_train.reset_index(drop=True).rename("target")
    ],
    axis=1
)


test_processed = pd.concat(
    [
        test_df[
            [
                "PATIENT",
                "DATE"
            ]
        ].reset_index(drop=True),

        X_test_imputed,

        y_test.reset_index(drop=True).rename("target")
    ],
    axis=1
)


# --------------------------------------------------
# Validate missing values
# --------------------------------------------------

print("\n==========================================")
print("MISSING VALUES AFTER IMPUTATION")
print("==========================================")

print(
    "Training missing values:",
    X_train_imputed.isna().sum().sum()
)

print(
    "Testing missing values:",
    X_test_imputed.isna().sum().sum()
)


# --------------------------------------------------
# Print training medians
# --------------------------------------------------

print("\n==========================================")
print("TRAINING MEDIANS USED")
print("==========================================")

for feature, median in zip(
    feature_columns,
    imputer.statistics_
):
    print(
        f"{feature}: {median:.6f}"
    )


# --------------------------------------------------
# Save
# --------------------------------------------------

train_processed.to_csv(
    TRAIN_OUTPUT,
    index=False
)

test_processed.to_csv(
    TEST_OUTPUT,
    index=False
)


# --------------------------------------------------
# Final validation
# --------------------------------------------------

print("\n==========================================")
print("PREPROCESSING COMPLETE")
print("==========================================")

print(
    "Training rows:",
    len(train_processed)
)

print(
    "Testing rows:",
    len(test_processed)
)

print(
    "Training features:",
    len(feature_columns)
)

print(
    "Training positives:",
    (train_processed["target"] == 1).sum()
)

print(
    "Testing positives:",
    (test_processed["target"] == 1).sum()
)

print("\nOutput files:")

print(TRAIN_OUTPUT)
print(TEST_OUTPUT)

print("\n==========================================")
print("DONE")
print("==========================================")