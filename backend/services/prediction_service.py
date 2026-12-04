import joblib
import pandas as pd
from pathlib import Path

from services.digital_twin_service import get_live_twin_state


BASE_DIR = Path(__file__).resolve().parents[2]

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


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    model = joblib.load(MODEL_FILE)

    with open(FEATURE_FILE, "r", encoding="utf-8") as file:

        features = [
            line.strip()
            for line in file
            if line.strip()
        ]

    return model, features


# ============================================================
# GENERATE DIGITAL TWIN PREDICTION
# ============================================================

def get_prediction(patient_id):

    # --------------------------------------------------------
    # 1. Retrieve live Digital Twin state
    # --------------------------------------------------------

    twin = get_live_twin_state(patient_id)

    if twin is None:
        return None

    current_state = twin["state"]

    # --------------------------------------------------------
    # 2. Load trained XGBoost model
    # --------------------------------------------------------

    model, features = load_model()

    # --------------------------------------------------------
    # 3. Validate required features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in features
        if feature not in current_state
        or current_state[feature] is None
    ]

    if missing_features:

        raise ValueError(
            "Digital Twin state is missing model features: "
            + ", ".join(missing_features)
        )

    # --------------------------------------------------------
    # 4. Prepare model input
    # --------------------------------------------------------

    X = pd.DataFrame(
        [[float(current_state[feature]) for feature in features]],
        columns=features
    )

    if X.isna().any().any():

        raise ValueError(
            "Model input contains missing values."
        )

    # --------------------------------------------------------
    # 5. Generate prediction probability
    # --------------------------------------------------------

    probability = float(
        model.predict_proba(X)[0][1]
    )

    prediction = int(probability >= 0.5)

    # --------------------------------------------------------
    # 6. Return prediction result
    # --------------------------------------------------------

    return {
        "patient_id": patient_id,
        "date": twin["date"],
        "risk_probability": probability,
        "risk_percentage": round(probability * 100, 2),
        "prediction": prediction,
        "model": "Digital Twin + XGBoost",
        "digital_twin": {
            "history": twin["history"],
            "state_update_number": twin["state_update_number"],
            "state_confidence": twin["state_confidence"]
        }
    }

