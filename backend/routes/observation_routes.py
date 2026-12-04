from flask import Blueprint, jsonify, request

from services.observation_service import (
    add_observation,
    get_patient_observations
)

observation_bp = Blueprint(
    "observation",
    __name__,
    url_prefix="/api/patients"
)


# ==========================================
# GET: Retrieve observation history
# ==========================================
@observation_bp.route(
    "/<patient_id>/observations",
    methods=["GET"]
)
def list_observations(patient_id):

    observations = get_patient_observations(patient_id)

    if observations is None:
        return jsonify({
            "error": "Patient not found"
        }), 404

    return jsonify({
        "patient_id": patient_id,
        "count": len(observations),
        "observations": observations
    }), 200


# ==========================================
# POST: Add a new observation
# ==========================================
@observation_bp.route(
    "/<patient_id>/observations",
    methods=["POST"]
)
def create_observation(patient_id):

    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "No observation data provided"
        }), 400

    required_fields = [
        "date",
        "bmi",
        "total_cholesterol",
        "hdl",
        "ldl",
        "triglycerides"
    ]

    for field in required_fields:
        if field not in data:
            return jsonify({
                "error": f"Missing field: {field}"
            }), 400

    try:
        result = add_observation(
            patient_id=patient_id,
            observation_date=data["date"],
            bmi=float(data["bmi"]),
            total_cholesterol=float(
                data["total_cholesterol"]
            ),
            hdl=float(data["hdl"]),
            ldl=float(data["ldl"]),
            triglycerides=float(
                data["triglycerides"]
            )
        )

    except (TypeError, ValueError) as e:
        print("OBSERVATION ERROR:", repr(e))

        return jsonify({
            "error": str(e)
        }), 400

    if result is None:
        return jsonify({
            "error": "Patient not found"
        }), 404

    print("OBSERVATION SAVED:", result)

    return jsonify({
        "message": "Observation added successfully",
        "observation": result
    }), 201