from flask import Blueprint, jsonify, request

from services.simulation_service import (
    get_current_state,
    run_simulation
)


# =====================================================
# BLUEPRINT
# =====================================================

simulation_bp = Blueprint(
    "simulation",
    __name__,
    url_prefix="/api/simulation"
)


# =====================================================
# GET CURRENT DIGITAL TWIN STATE
# =====================================================

@simulation_bp.route(
    "/state/<patient_id>",
    methods=["GET"]
)
def simulation_state(patient_id):

    latest = get_current_state(
        patient_id
    )

    if latest is None:

        return jsonify({
            "error": "Patient not found"
        }), 404


    return jsonify({

        "patient_id":
            patient_id,

        "state": {

            "bmi":
                float(
                    latest["adaptive_bmi"]
                ),

            "total_cholesterol":
                float(
                    latest[
                        "adaptive_total_cholesterol"
                    ]
                ),

            "triglycerides":
                float(
                    latest[
                        "adaptive_triglycerides"
                    ]
                )
        }

    })


# =====================================================
# RUN WHAT-IF SIMULATION
# =====================================================

@simulation_bp.route(
    "/<patient_id>",
    methods=["POST"]
)
def simulation(patient_id):

    data = request.get_json(
        silent=True
    )


    if not data:

        return jsonify({
            "error":
                "No simulation data provided"
        }), 400


    # ---------------------------------------------
    # Validate input
    # ---------------------------------------------

    try:

        bmi = float(
            data["bmi"]
        )

        total_cholesterol = float(
            data["total_cholesterol"]
        )

        triglycerides = float(
            data["triglycerides"]
        )

    except (
        KeyError,
        TypeError,
        ValueError
    ):

        return jsonify({
            "error":
                "Invalid simulation values"
        }), 400


    # ---------------------------------------------
    # Run model
    # ---------------------------------------------

    result = run_simulation(

        patient_id,

        bmi,

        total_cholesterol,

        triglycerides

    )


    if result is None:

        return jsonify({
            "error":
                "Patient not found"
        }), 404


    return jsonify(result)