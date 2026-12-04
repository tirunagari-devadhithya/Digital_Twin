import pandas as pd
from pathlib import Path

from database.database import (
    register_patient,
    get_connection
)


BASE_DIR = Path(__file__).resolve().parents[2]

STATE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_dynamic.csv"
)

MEASUREMENTS = [
    "bmi",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides"
]


def load_patient_data():

    df = pd.read_csv(STATE_FILE)

    df["DATE"] = pd.to_datetime(
        df["DATE"],
        errors="coerce",
        utc=True
    )

    df = df.dropna(
        subset=["DATE", "PATIENT"]
    ).copy()

    df["PATIENT"] = df["PATIENT"].astype(str)

    return df


def get_patient_observations_from_db(patient_id):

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

        return [
            dict(row)
            for row in rows
        ]

    finally:
        connection.close()


def get_patient(patient_id):

    # 1. Load historical patient data

    df = load_patient_data()

    patient_data = df[
        df["PATIENT"] == patient_id
    ].copy()

    if patient_data.empty:
        return None

    register_patient(patient_id)

    # 2. Convert historical records

    records = []

    for _, row in patient_data.iterrows():

        record = {
            "DATE": row["DATE"],
            "PATIENT": patient_id,
            "_source": "historical"
        }

        for feature in MEASUREMENTS:

            record[feature] = pd.to_numeric(
                row.get(feature),
                errors="coerce"
            )

        records.append(record)

    # 3. Retrieve SQLite observations

    observations = get_patient_observations_from_db(
        patient_id
    )

    sqlite_records = []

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
            "_source": "sqlite"
        }

        for feature in MEASUREMENTS:

            record[feature] = pd.to_numeric(
                observation[feature],
                errors="coerce"
            )

        sqlite_records.append(record)

    # 4. Keep only the latest SQLite observation
    #    for each date

    sqlite_df = pd.DataFrame(sqlite_records)

    if not sqlite_df.empty:

        sqlite_df = sqlite_df.drop_duplicates(
            subset=["DATE"],
            keep="last"
        )

    # 5. Combine historical and SQLite records

    historical_df = pd.DataFrame(records)

    combined = pd.concat(
        [
            historical_df,
            sqlite_df
        ],
        ignore_index=True
    )

    if combined.empty:
        return None

    # 6. Sort chronologically

    combined = combined.sort_values(
        "DATE",
        kind="stable"
    ).reset_index(drop=True)

    # 7. Get latest patient state

    latest = combined.iloc[-1]

    current_state = {}

    for feature in MEASUREMENTS:

        value = latest[feature]

        current_state[feature] = (
            round(float(value), 2)
            if pd.notna(value)
            else None
        )

    # 8. Calculate history

    history_count = len(combined)

    # 9. Return patient information

    return {
        "patient_id": patient_id,
        "date": latest["DATE"].strftime("%Y-%m-%d"),
        "state": current_state,
        "history": history_count
    }