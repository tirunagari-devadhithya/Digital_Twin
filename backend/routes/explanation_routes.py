from flask import Blueprint, jsonify

from services.explanation_service import (
    get_patient_explanation
)


explanation_bp = Blueprint(
    "explanation",
    __name__,
    url_prefix="/api/explanation"
)


@explanation_bp.route(
    "/<patient_id>",
    methods=["GET"]
)
def explanation(patient_id):

    result = get_patient_explanation(
        patient_id
    )

    if result is None:

        return jsonify({
            "error": "Explanation not found"
        }), 404

    return jsonify(result)