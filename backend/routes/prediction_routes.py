from flask import Blueprint, jsonify

from services.prediction_service import get_prediction


prediction_bp = Blueprint(
    "prediction",
    __name__,
    url_prefix="/api/prediction"
)


@prediction_bp.route("/<patient_id>", methods=["GET"])
def prediction(patient_id):

    result = get_prediction(patient_id)

    if result is None:

        return jsonify({
            "error": "Patient not found"
        }), 404

    return jsonify(result)