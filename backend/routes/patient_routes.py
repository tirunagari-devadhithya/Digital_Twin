from flask import Blueprint, jsonify

from services.patient_service import get_patient


patient_bp = Blueprint(
    "patient",
    __name__,
    url_prefix="/api/patients"
)


@patient_bp.route("/<patient_id>", methods=["GET"])
def patient(patient_id):

    data = get_patient(patient_id)

    if data is None:

        return jsonify({
            "error": "Patient not found"
        }), 404

    return jsonify(data)