from datetime import date, datetime

from database.database import get_connection


def add_observation(
    patient_id,
    observation_date,
    bmi,
    total_cholesterol,
    hdl,
    ldl,
    triglycerides
):

    # ------------------------------------------
    # Validate observation date
    # ------------------------------------------

    try:
        parsed_date = date.fromisoformat(
            str(observation_date)
        )
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid observation date. Use YYYY-MM-DD."
        )

    if parsed_date > date.today():
        raise ValueError(
            "Observation date cannot be in the future."
        )

    # ------------------------------------------
    # Validate measurement ranges
    # ------------------------------------------

    measurements = {
        "BMI": (bmi, 5, 80),
        "Total cholesterol": (
            total_cholesterol, 50, 500
        ),
        "HDL": (hdl, 10, 150),
        "LDL": (ldl, 10, 400),
        "Triglycerides": (
            triglycerides, 20, 1000
        )
    }

    for name, (value, minimum, maximum) in measurements.items():

        if value is None or not minimum <= value <= maximum:
            raise ValueError(
                f"{name} must be between {minimum} and {maximum}."
            )

    # ------------------------------------------
    # Save observation in SQLite
    # ------------------------------------------

    connection = get_connection()

    try:

        # Ensure the patient is registered
        patient = connection.execute(
            """
            SELECT patient_id
            FROM patients
            WHERE patient_id = ?
            """,
            (patient_id,)
        ).fetchone()

        if patient is None:
            return None

        cursor = connection.execute(
            """
            INSERT INTO observations (
                patient_id,
                observation_date,
                bmi,
                total_cholesterol,
                hdl,
                ldl,
                triglycerides
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                parsed_date.isoformat(),
                float(bmi),
                float(total_cholesterol),
                float(hdl),
                float(ldl),
                float(triglycerides)
            )
        )

        connection.commit()

        observation_id = cursor.lastrowid

        return {
            "id": observation_id,
            "patient_id": patient_id,
            "date": parsed_date.isoformat(),
            "bmi": float(bmi),
            "total_cholesterol": float(
                total_cholesterol
            ),
            "hdl": float(hdl),
            "ldl": float(ldl),
            "triglycerides": float(
                triglycerides
            )
        }

    finally:
        connection.close()

def get_patient_observations(patient_id):

    connection = get_connection()

    try:

        # Verify that the patient exists
        patient = connection.execute(
            """
            SELECT patient_id
            FROM patients
            WHERE patient_id = ?
            """,
            (patient_id,)
        ).fetchone()

        if patient is None:
            return None

        # Retrieve observations in chronological order
        rows = connection.execute(
            """
            SELECT
                id,
                patient_id,
                observation_date,
                bmi,
                total_cholesterol,
                hdl,
                ldl,
                triglycerides,
                created_at
            FROM observations
            WHERE patient_id = ?
            ORDER BY observation_date ASC, id ASC
            """,
            (patient_id,)
        ).fetchall()

        return [
            {
                "id": row["id"],
                "patient_id": row["patient_id"],
                "date": row["observation_date"],
                "bmi": row["bmi"],
                "total_cholesterol": row["total_cholesterol"],
                "hdl": row["hdl"],
                "ldl": row["ldl"],
                "triglycerides": row["triglycerides"],
                "created_at": row["created_at"]
            }
            for row in rows
        ]

    finally:
        connection.close()