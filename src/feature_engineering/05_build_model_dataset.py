import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_rolling.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_dataset.csv"
)


print("Loading patient state data...")

df = pd.read_csv(INPUT_FILE)

df["DATE"] = pd.to_datetime(
    df["DATE"],
    utc=True
)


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
# Create model dataset
# --------------------------------------------------

model_df = df[
    [
        "PATIENT",
        "DATE",
        *feature_columns,
        "target"
    ]
].copy()


# --------------------------------------------------
# Check duplicate patient states
# --------------------------------------------------

duplicates = model_df.duplicated(
    subset=["PATIENT", "DATE"]
).sum()

print("\nDuplicate patient/date states:", duplicates)


# --------------------------------------------------
# Check feature availability
# --------------------------------------------------

print("\n==========================================")
print("FEATURE SUMMARY")
print("==========================================")

print(
    "Number of features:",
    len(feature_columns)
)

print("\nFeatures:")

for i, feature in enumerate(
    feature_columns,
    start=1
):
    print(
        f"{i:02d}. {feature}"
    )


# --------------------------------------------------
# Missing-value summary
# --------------------------------------------------

print("\n==========================================")
print("MISSING VALUES")
print("==========================================")

missing = (
    model_df[feature_columns]
    .isna()
    .sum()
)

missing_percentage = (
    missing / len(model_df) * 100
)

missing_summary = pd.DataFrame({
    "missing": missing,
    "percentage": missing_percentage
})

print(
    missing_summary[
        missing_summary["missing"] > 0
    ]
)


# --------------------------------------------------
# Target distribution
# --------------------------------------------------

print("\n==========================================")
print("TARGET DISTRIBUTION")
print("==========================================")

print(
    model_df["target"]
    .value_counts()
    .sort_index()
)

print("\nTarget percentages:")

print(
    model_df["target"]
    .value_counts(
        normalize=True
    )
    .sort_index()
    .mul(100)
)


# --------------------------------------------------
# Patient distribution
# --------------------------------------------------

print("\n==========================================")
print("PATIENT SUMMARY")
print("==========================================")

print(
    "Patients:",
    model_df["PATIENT"].nunique()
)

print(
    "States:",
    len(model_df)
)

print(
    "Positive patients:",
    model_df.loc[
        model_df["target"] == 1,
        "PATIENT"
    ].nunique()
)


# --------------------------------------------------
# Save
# --------------------------------------------------

model_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==========================================")
print("MODEL DATASET CREATED")
print("==========================================")

print("Output:")
print(OUTPUT_FILE)

print("\nRows:", len(model_df))

print(
    "Columns:",
    len(model_df.columns)
)

print("\n==========================================")
print("DONE")
print("==========================================")