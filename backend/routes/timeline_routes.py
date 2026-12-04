from flask import Blueprint, jsonify

from services.timeline_service import (
    get_patient_timeline
)


timeline_bp = Blueprint(
    "timeline",
    __name__,
    url_prefix="/api/patients"
)


@timeline_bp.route(
    "/<patient_id>/timeline",
    methods=["GET"]
)
def patient_timeline(patient_id):

    result = get_patient_timeline(
        patient_id
    )

    if result is None:

        return jsonify({
            "error": "Patient not found"
        }), 404

    return jsonify(result)