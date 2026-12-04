// ============================================================
// Patient Session
// Central source for the currently selected patient
// ============================================================


function getCurrentPatient() {

    const patientId =
        localStorage.getItem("currentPatient");

    if (!patientId) {

        console.warn(
            "No patient is currently selected."
        );

        return null;
    }

    return patientId;
}


function requirePatient() {

    const patientId =
        getCurrentPatient();

    if (!patientId) {

        window.location.href =
            "login.html";

        return null;
    }

    return patientId;
}


function setCurrentPatient(patientId) {

    if (
        !patientId ||
        !patientId.trim()
    ) {
        return false;
    }

    localStorage.setItem(
        "currentPatient",
        patientId.trim()
    );

    return true;
}


function clearCurrentPatient() {

    localStorage.removeItem(
        "currentPatient"
    );
}


// ============================================================
// UPDATE PATIENT IDENTITY
// ============================================================

function initializePatientIdentity() {

    const patientId =
        getCurrentPatient();

    if (!patientId) {
        return;
    }


    // -----------------------------------------
    // Patient name
    // -----------------------------------------

    const patientNameElements =
        document.querySelectorAll(
            "#patientName, #profileName"
        );

    patientNameElements.forEach(
        element => {

            element.textContent =
                "Patient";

        }
    );


    // -----------------------------------------
    // Patient ID
    // -----------------------------------------

    const patientIdElements =
        document.querySelectorAll(
            "#patientIdDisplay, #profileId, #infoPatientId"
        );

    patientIdElements.forEach(
        element => {

            element.textContent =
                patientId;

        }
    );


    // -----------------------------------------
    // Patient avatar
    // -----------------------------------------

    const avatar =
        document.getElementById(
            "patientAvatar"
        );

    if (avatar) {

        avatar.textContent =
            patientId
                .charAt(0)
                .toUpperCase();

    }

}


// ============================================================
// INITIALIZE IDENTITY WHEN PAGE LOADS
// ============================================================

document.addEventListener(
    "DOMContentLoaded",
    initializePatientIdentity
);