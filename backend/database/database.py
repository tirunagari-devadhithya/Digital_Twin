import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

DATABASE_DIR = BASE_DIR / "data" / "database"

DATABASE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATABASE_FILE = DATABASE_DIR / "health_twin.db"


def get_connection():

    connection = sqlite3.connect(
        DATABASE_FILE
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            observation_date TEXT NOT NULL,
            bmi REAL NOT NULL,
            total_cholesterol REAL NOT NULL,
            hdl REAL NOT NULL,
            ldl REAL NOT NULL,
            triglycerides REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id)
                REFERENCES patients(patient_id)
        )
    """)

    connection.commit()

    connection.close()

def register_patient(patient_id):

    connection = get_connection()

    try:
        connection.execute(
            """
            INSERT OR IGNORE INTO patients (patient_id)
            VALUES (?)
            """,
            (patient_id,)
        )

        connection.commit()

    finally:
        connection.close()