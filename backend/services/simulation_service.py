import pandas as pd
import joblib
from pathlib import Path


# =====================================================
# PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

STATE_FILE = BASE_DIR/"data"/"processed"/"application_digital_twin_state.csv"

MODEL_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_model.joblib"
)

FEATURE_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "twin_xgboost_features.txt"
)


# =====================================================
# LOAD MODEL
# =====================================================

def load_model():

    model = joblib.load(MODEL_FILE)

    with open(FEATURE_FILE, "r") as file:

        features = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return model, features


# =====================================================
# GET CURRENT DIGITAL TWIN STATE
# =====================================================

def get_current_state(patient_id):

    df = pd.read_csv(STATE_FILE)

    patient_data = df[
        df["PATIENT"] == patient_id
    ].copy()

    if patient_data.empty:
        return None

    patient_data["DATE"] = pd.to_datetime(
        patient_data["DATE"]
    )

    patient_data = patient_data.sort_values(
        "DATE"
    )

    latest = patient_data.iloc[-1]

    return latest


# =====================================================
# CALCULATE MODEL PROBABILITY
# =====================================================

def calculate_probability(
    patient_id,
    bmi,
    total_cholesterol,
    triglycerides
):

    latest = get_current_state(patient_id)

    if latest is None:
        return None

    model, features = load_model()


    # Start with the patient's actual
    # adaptive Digital Twin state.

    scenario = {}

    for feature in features:

        scenario[feature] = float(
            latest[feature]
        )


    # Apply hypothetical changes.

    scenario["adaptive_bmi"] = float(
        bmi
    )

    scenario["adaptive_total_cholesterol"] = float(
        total_cholesterol
    )

    scenario["adaptive_triglycerides"] = float(
        triglycerides
    )


    # Build model input using the
    # exact feature order used during training.

    X = pd.DataFrame(
        [
            [
                scenario[feature]
                for feature in features
            ]
        ],
        columns=features
    )


    probability = model.predict_proba(
        X
    )[0][1]


    return float(probability)


# =====================================================
# RUN WHAT-IF SIMULATION
# =====================================================

def run_simulation(
    patient_id,
    bmi,
    total_cholesterol,
    triglycerides
):

    latest = get_current_state(
        patient_id
    )

    if latest is None:
        return None


    # ---------------------------------------------
    # Baseline Digital Twin state
    # ---------------------------------------------

    baseline_bmi = float(
        latest["adaptive_bmi"]
    )

    baseline_cholesterol = float(
        latest["adaptive_total_cholesterol"]
    )

    baseline_triglycerides = float(
        latest["adaptive_triglycerides"]
    )


    # ---------------------------------------------
    # Baseline prediction
    # ---------------------------------------------

    baseline_probability = calculate_probability(

        patient_id,

        baseline_bmi,

        baseline_cholesterol,

        baseline_triglycerides

    )


    # ---------------------------------------------
    # Scenario prediction
    # ---------------------------------------------

    scenario_probability = calculate_probability(

        patient_id,

        bmi,

        total_cholesterol,

        triglycerides

    )


    # ---------------------------------------------
    # Difference
    # ---------------------------------------------

    probability_change = (
        scenario_probability
        - baseline_probability
    )


    percentage_point_change = (
        probability_change * 100
    )


    # ---------------------------------------------
    # Return result
    # ---------------------------------------------

    return {

        "patient_id":
            patient_id,

        "baseline": {

            "bmi":
                baseline_bmi,

            "total_cholesterol":
                baseline_cholesterol,

            "triglycerides":
                baseline_triglycerides,

            "risk_probability":
                baseline_probability,

            "risk_percentage":
                baseline_probability * 100
        },

        "scenario": {

            "bmi":
                float(bmi),

            "total_cholesterol":
                float(total_cholesterol),

            "triglycerides":
                float(triglycerides),

            "risk_probability":
                scenario_probability,

            "risk_percentage":
                scenario_probability * 100
        },

        "change": {

            "probability":
                probability_change,

            "percentage_points":
                percentage_point_change
        },

        "model":
            "Digital Twin + XGBoost"
    }