import pandas as pd
from pathlib import Path
from math import exp

from database.database import get_connection
from services.patient_service import load_patient_data


BASE_DIR = Path(__file__).resolve().parents[2]

ALPHA = 0.30

MEASUREMENTS = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


def get_live_twin_state(patient_id):

    # 1. Load historical patient data

    historical_df = load_patient_data()

    historical_df = historical_df[
        historical_df["PATIENT"] == patient_id
    ].copy()

    if historical_df.empty:
        return None

    historical_df["DATE"] = pd.to_datetime(
        historical_df["DATE"],
        errors="coerce",
        utc=True
    )

    historical_df = historical_df.dropna(
        subset=["DATE"]
    )

    records = []

    # 2. Convert historical records into a common format

    for _, row in historical_df.iterrows():

        record = {
            "DATE": row["DATE"],
            "PATIENT": patient_id
        }

        for feature in MEASUREMENTS:

            record[feature] = pd.to_numeric(
                row.get(feature),
                errors="coerce"
            )

        records.append(record)

    # 3. Retrieve observations from SQLite

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT id, observation_date, bmi,
                   total_cholesterol, hdl,
                   ldl, triglycerides
            FROM observations
            WHERE patient_id = ?
            ORDER BY observation_date ASC, id ASC
            """,
            (patient_id,)
        ).fetchall()

        observations = [
            dict(row) for row in rows
        ]

    finally:
        connection.close()

    # 4. Convert SQLite observations into the common format

    observation_records = []

    for observation in observations:

        observation_date = pd.to_datetime(
            observation["observation_date"],
            errors="coerce",
            utc=True
        )

        if pd.isna(observation_date):
            continue

        record = {
            "DATE": observation_date,
            "PATIENT": patient_id,
            "_source": "sqlite",
            "_id": observation["id"]
        }

        for feature in MEASUREMENTS:

            record[feature] = pd.to_numeric(
                observation[feature],
                errors="coerce"
            )

        observation_records.append(record)

    # 5. Combine historical and SQLite observations

    historical_records = []

    for record in records:

        historical_record = record.copy()
        historical_record["_source"] = "historical"
        historical_record["_id"] = None

        historical_records.append(historical_record)

    combined = pd.DataFrame(
        historical_records + observation_records
    )

    if combined.empty:
        return None

    # 6. Sort observations chronologically

    combined = combined.sort_values(
        ["DATE"],
        kind="stable"
    ).reset_index(drop=True)

    # 7. Keep only the latest SQLite observation
    #    when multiple SQLite observations have the same date.

    if not combined.empty:

        sqlite_mask = combined["_source"] == "sqlite"

        sqlite_records = combined[sqlite_mask].copy()

        historical_records_df = combined[
            ~sqlite_mask
        ].copy()

        sqlite_records = sqlite_records.drop_duplicates(
            subset=["DATE"],
            keep="last"
        )

        combined = pd.concat(
            [
                historical_records_df,
                sqlite_records
            ],
            ignore_index=True
        )

        combined = combined.sort_values(
            "DATE",
            kind="stable"
        ).reset_index(drop=True)

    # 8. Validate measurement values

    for feature in MEASUREMENTS:

        combined[feature] = pd.to_numeric(
            combined[feature],
            errors="coerce"
        )

    # Do not calculate the twin using incomplete measurements.

    combined = combined.dropna(
        subset=MEASUREMENTS
    ).reset_index(drop=True)

    if combined.empty:
        return None

    # 9. Calculate raw deltas and initialize adaptive columns

    for feature in MEASUREMENTS:

        combined[f"delta_{feature}"] = (
            combined[feature].diff().fillna(0.0)
        )

        combined[f"adaptive_{feature}"] = float("nan")

        combined[f"adaptive_delta_{feature}"] = float("nan")

    # 10. Calculate adaptive patient state using EMA

    previous_state = {}
    previous_delta_state = {}

    for index, row in combined.iterrows():

        for feature in MEASUREMENTS:

            current_value = float(row[feature])

            adaptive_name = f"adaptive_{feature}"

            # Adaptive measurement

            if feature not in previous_state:

                adaptive_value = current_value

            else:

                adaptive_value = (
                    ALPHA * current_value
                    + (1 - ALPHA) * previous_state[feature]
                )

            combined.at[index, adaptive_name] = adaptive_value

            previous_state[feature] = adaptive_value

            # Adaptive delta

            delta_value = float(
                row[f"delta_{feature}"]
            )

            delta_name = f"adaptive_delta_{feature}"

            if feature not in previous_delta_state:

                adaptive_delta = delta_value

            else:

                adaptive_delta = (
                    ALPHA * delta_value
                    + (1 - ALPHA) * previous_delta_state[feature]
                )

            combined.at[index, delta_name] = adaptive_delta

            previous_delta_state[feature] = adaptive_delta

    # 11. Get the latest patient state

    latest = combined.iloc[-1]

    state = {}

    for feature in MEASUREMENTS:

        columns = [
            feature,
            f"adaptive_{feature}",
            f"adaptive_delta_{feature}"
        ]

        for column in columns:

            value = latest[column]

            state[column] = (
                float(value)
                if pd.notna(value)
                else None
            )

    # 12. Calculate state update count and confidence indicator

    update_number = len(combined)

    state_confidence = 1 - exp(
        -update_number / 5
    )

    # 13. Return digital twin state

    return {
        "patient_id": patient_id,
        "date": latest["DATE"].strftime("%Y-%m-%d"),
        "state": state,
        "history": update_number,
        "state_update_number": update_number,
        "state_confidence": state_confidence
    }