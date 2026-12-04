import pandas as pd
from pathlib import Path

from database.database import get_connection


BASE_DIR = Path(__file__).resolve().parents[2]

STATE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "patient_state_dynamic.csv"
)


def get_patient_timeline(patient_id):

    # ==========================================
    # 1. LOAD HISTORICAL CSV DATA
    # ==========================================

    df = pd.read_csv(STATE_FILE)

    df["PATIENT"] = df["PATIENT"].astype(str)

    patient_data = df[
        df["PATIENT"] == str(patient_id)
    ].copy()

    if not patient_data.empty:

        patient_data["DATE"] = pd.to_datetime(
            patient_data["DATE"],
            errors="coerce",
            utc=True
        )

        patient_data = patient_data.dropna(
            subset=["DATE"]
        )

        historical_records = []

        for _, row in patient_data.iterrows():

            historical_records.append({
                "date": row["DATE"],
                "bmi": row["bmi"],
                "total_cholesterol": row["total_cholesterol"],
                "hdl": row["hdl"],
                "ldl": row["ldl"],
                "triglycerides": row["triglycerides"],
                "target": row.get("target", None)
            })

    else:
        historical_records = []

    # ==========================================
    # 2. LOAD NEW OBSERVATIONS FROM SQLITE
    # ==========================================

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

        for row in rows:

            historical_records.append({
                "date": pd.to_datetime(
                    row["observation_date"],
                    errors="coerce",
                    utc=True
                ),
                "bmi": row["bmi"],
                "total_cholesterol": row["total_cholesterol"],
                "hdl": row["hdl"],
                "ldl": row["ldl"],
                "triglycerides": row["triglycerides"],
                "target": None
            })

    finally:
        connection.close()

    # ==========================================
    # 3. COMBINE ALL OBSERVATIONS
    # ==========================================

    if not historical_records:
        return None

    combined = pd.DataFrame(historical_records)

    combined["date"] = pd.to_datetime(
        combined["date"],
        errors="coerce",
        utc=True
    )

    combined = combined.dropna(
        subset=["date"]
    )

    # ==========================================
    # 4. REMOVE SAME-DAY DUPLICATES
    # Keep the latest observation for each date.
    # SQLite observations are appended after CSV.
    # ==========================================

    combined["date_key"] = (
        combined["date"].dt.strftime("%Y-%m-%d")
    )

    combined = combined.drop_duplicates(
        subset=["date_key"],
        keep="last"
    )

    combined = combined.sort_values(
        "date"
    ).reset_index(drop=True)

    # ==========================================
    # 5. FORMAT TIMELINE
    # ==========================================

    timeline = []

    measurements = [
        "bmi",
        "total_cholesterol",
        "hdl",
        "ldl",
        "triglycerides"
    ]

    for _, row in combined.iterrows():

        item = {
            "date": row["date"].strftime("%Y-%m-%d")
        }

        for feature in measurements:

            value = row[feature]

            item[feature] = (
                None
                if pd.isna(value)
                else round(float(value), 2)
            )

        target = row["target"]

        item["target"] = (
            None
            if pd.isna(target)
            else int(target)
        )

        timeline.append(item)

    # ==========================================
    # 6. RETURN API RESPONSE
    # ==========================================

    return {
        "patient_id": patient_id,
        "total_states": len(timeline),
        "timeline": timeline
    }