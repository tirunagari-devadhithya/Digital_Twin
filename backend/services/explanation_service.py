import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

SHAP_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "shap_patient_explanation.csv"
)


def get_patient_explanation(patient_id):

    df = pd.read_csv(SHAP_FILE)

    patient_data = df[
        df["PATIENT"] == patient_id
    ].copy()

    if patient_data.empty:
        return None

    row = patient_data.iloc[0]

    return {
        "patient_id": patient_id,

        "shap_values": {
            "adaptive_delta_bmi":
                float(row["adaptive_delta_bmi"]),

            "adaptive_bmi":
                float(row["adaptive_bmi"]),

            "adaptive_hdl":
                float(row["adaptive_hdl"]),

            "adaptive_ldl":
                float(row["adaptive_ldl"]),

            "adaptive_delta_ldl":
                float(row["adaptive_delta_ldl"]),

            "adaptive_delta_triglycerides":
                float(row["adaptive_delta_triglycerides"]),

            "adaptive_total_cholesterol":
                float(row["adaptive_total_cholesterol"]),

            "adaptive_triglycerides":
                float(row["adaptive_triglycerides"]),

            "adaptive_delta_total_cholesterol":
                float(row["adaptive_delta_total_cholesterol"]),

            "adaptive_delta_hdl":
                float(row["adaptive_delta_hdl"])
        }
    }