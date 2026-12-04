from flask import Flask, jsonify
from flask_cors import CORS

from routes.observation_routes import observation_bp
from routes.patient_routes import patient_bp
from routes.prediction_routes import prediction_bp
from routes.timeline_routes import timeline_bp
from routes.explanation_routes import explanation_bp
from routes.simulation_routes import simulation_bp
from database.database import initialize_database

app = Flask(__name__)

CORS(app)

initialize_database()


# =====================================================
# APP
# =====================================================

app = Flask(__name__)

CORS(app)


# =====================================================
# ROUTES
# =====================================================

app.register_blueprint(
    patient_bp
)

app.register_blueprint(
    prediction_bp
)

app.register_blueprint(observation_bp)

app.register_blueprint(
    timeline_bp
)

app.register_blueprint(
    explanation_bp
)

app.register_blueprint(
    simulation_bp
)


# =====================================================
# HOME
# =====================================================

@app.route("/")
def home():

    return jsonify({

        "project":
            "Adaptive Patient-State Digital Twin",

        "status":
            "running",

        "message":
            "Digital Twin backend is running"

    })


# =====================================================
# HEALTH CHECK
# =====================================================

@app.route("/api/health")
def health():

    return jsonify({

        "status":
            "healthy",

        "service":
            "digital-twin-api"

    })


# =====================================================
# START SERVER
# =====================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True

    )