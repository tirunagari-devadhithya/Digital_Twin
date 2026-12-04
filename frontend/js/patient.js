const API_BASE = "http://127.0.0.1:5000";

const patientId = requirePatient();


// ==========================================
// LOAD PATIENT
// ==========================================

async function loadPatient() {

    if (!patientId) return false;

    try {

        const response = await fetch(
            `${API_BASE}/api/patients/${encodeURIComponent(patientId)}`
        );

        if (!response.ok) {
            throw new Error(
                `Patient API returned ${response.status}`
            );
        }

        const patient = await response.json();

        updatePatientPage(patient);

        return true;

    } catch (error) {

        console.error("Patient loading error:", error);

        return false;
    }
}


// ==========================================
// UPDATE PATIENT PAGE
// ==========================================

function updatePatientPage(patient) {

    const state = patient.state || {};

    setText("patientIdDisplay", patient.patient_id);
    setText("profileId", patient.patient_id);
    setText("infoPatientId", patient.patient_id);

    updateStateValues(state);

    setText("stateUpdates", patient.history ?? "--");

    setText(
        "latestObservation",
        patient.date ? formatDate(patient.date) : "--"
    );

    const confidence =
        1 - Math.exp(-Number(patient.history || 0) / 5);

    setText(
        "stateConfidence",
        `${Math.round(confidence * 100)}%`
    );
}


// ==========================================
// UPDATE CURRENT HEALTH VALUES
// ==========================================

function updateStateValues(state) {

    const values = document.querySelectorAll(
        ".profile-state-item strong"
    );

    if (values.length < 5) {

        console.warn(
            "Could not find all five health-state elements."
        );

        return;
    }

    values[0].textContent = formatNumber(state.bmi);

    values[1].textContent =
        formatNumber(state.total_cholesterol);

    values[2].textContent = formatNumber(state.hdl);

    values[3].textContent = formatNumber(state.ldl);

    values[4].textContent =
        formatNumber(state.triglycerides);
}


// ==========================================
// ADD HEALTH OBSERVATION
// ==========================================

async function addObservation(event) {

    if (event) {
        event.preventDefault();
    }

    const button = document.getElementById(
        "addObservationButton"
    );

    const message = document.getElementById(
        "observationMessage"
    );

    if (!patientId) {

        if (message) {
            message.textContent = "No patient selected.";
        }

        return;
    }

    const fields = {
        date: document.getElementById(
            "observationDate"
        ),

        bmi: document.getElementById(
            "observationBMI"
        ),

        total_cholesterol: document.getElementById(
            "observationCholesterol"
        ),

        hdl: document.getElementById(
            "observationHDL"
        ),

        ldl: document.getElementById(
            "observationLDL"
        ),

        triglycerides: document.getElementById(
            "observationTriglycerides"
        )
    };

    // Check that the required HTML elements exist.

    for (const [name, element] of Object.entries(fields)) {

        if (!element) {

            console.error(
                `Observation input element missing: ${name}`
            );

            if (message) {
                message.textContent =
                    "Observation form is missing a field.";
            }

            return;
        }
    }

    // Validate inputs.

    for (const [name, element] of Object.entries(fields)) {

        if (element.value.trim() === "") {

            if (message) {
                message.textContent =
                    "Please fill in all observation fields.";
            }

            element.focus();

            return;
        }
    }

    const payload = {
        date: fields.date.value,
        bmi: Number(fields.bmi.value),
        total_cholesterol:
            Number(fields.total_cholesterol.value),
        hdl: Number(fields.hdl.value),
        ldl: Number(fields.ldl.value),
        triglycerides:
            Number(fields.triglycerides.value)
    };

    // Check numeric values.

    const numericFields = [
        "bmi",
        "total_cholesterol",
        "hdl",
        "ldl",
        "triglycerides"
    ];

    for (const name of numericFields) {

        if (!Number.isFinite(payload[name])) {

            if (message) {
                message.textContent =
                    `Enter a valid number for ${name.replaceAll("_", " ")}.`;
            }

            return;
        }
    }

    if (button) {
        button.disabled = true;
    }

    if (message) {
        message.textContent = "Saving observation...";
    }

    try {

        console.log(
            "Submitting observation:",
            payload
        );

        const response = await fetch(
            `${API_BASE}/api/patients/${encodeURIComponent(patientId)}/observations`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(payload)
            }
        );

        const result = await response.json();

        console.log(
            "Observation POST response:",
            response.status,
            result
        );

        if (!response.ok) {

            throw new Error(
                result.error ||
                `Unable to save observation (${response.status}).`
            );
        }

        if (message) {
            message.textContent =
                "Observation saved. Refreshing history...";
        }

        // Confirm the saved observation is retrievable.

        const historyUpdated = await loadObservations();

        if (!historyUpdated) {

            if (message) {
                message.textContent =
                    "Observation saved, but history could not be refreshed. Check the console.";
            }

            return;
        }

        // Refresh the patient profile.

        await loadPatient();

        // Clear fields only after the POST succeeds.

        Object.values(fields).forEach(element => {
            element.value = "";
        });

        if (message) {
            message.textContent =
                "✓ Observation added successfully.";
        }

    } catch (error) {

        console.error(
            "Observation submission failed:",
            error
        );

        if (message) {
            message.textContent =
                `✕ ${error.message}`;
        }

    } finally {

        if (button) {
            button.disabled = false;
        }
    }
}


// ==========================================
// INITIALIZE OBSERVATION FORM
// ==========================================

function initializeObservationForm() {

    const button = document.getElementById(
        "addObservationButton"
    );

    if (!button) {

        console.warn(
            "Add observation button was not found."
        );

        return;
    }

    // Prevent accidentally attaching the listener twice.

    if (button.dataset.listenerAttached === "true") {
        return;
    }

    button.addEventListener(
        "click",
        addObservation
    );

    button.dataset.listenerAttached = "true";
}


// ==========================================
// LOAD OBSERVATION HISTORY FROM SQLITE API
// ==========================================

async function loadObservations() {

    const historyBody = document.getElementById(
        "observationHistoryBody"
    );

    if (!historyBody || !patientId) {

        console.error(
            "Observation table or patient ID is missing."
        );

        return false;
    }

    historyBody.replaceChildren();

    showHistoryMessage(
        historyBody,
        "Loading observations..."
    );

    try {

        const response = await fetch(
            `${API_BASE}/api/patients/${encodeURIComponent(patientId)}/observations`
        );

        const result = await response.json();

        console.log(
            "Observation history response:",
            response.status,
            result
        );

        if (!response.ok) {

            throw new Error(
                result.error ||
                `History API returned ${response.status}`
            );
        }

        if (!Array.isArray(result.observations)) {

            throw new Error(
                "The API response does not contain an observations array."
            );
        }

        historyBody.replaceChildren();

        const observations = [...result.observations];

        if (observations.length === 0) {

            showHistoryMessage(
                historyBody,
                "No observations recorded yet."
            );

            return true;
        }

        // Display newest observations first.

        observations.sort((a, b) => {

            const dateComparison =
                String(b.date).localeCompare(String(a.date));

            if (dateComparison !== 0) {
                return dateComparison;
            }

            return Number(b.id || 0) - Number(a.id || 0);
        });

        observations.forEach(observation => {

            const row = document.createElement("tr");

            const values = [
                observation.date
                    ? formatDate(observation.date)
                    : "--",

                formatNumber(observation.bmi),

                formatNumber(
                    observation.total_cholesterol
                ),

                formatNumber(observation.hdl),

                formatNumber(observation.ldl),

                formatNumber(
                    observation.triglycerides
                )
            ];

            values.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);
            });

            historyBody.appendChild(row);
        });

        console.log(
            `Rendered ${observations.length} SQLite observations.`
        );

        return true;

    } catch (error) {

        console.error(
            "Observation history error:",
            error
        );

        historyBody.replaceChildren();

        showHistoryMessage(
            historyBody,
            `Unable to load observations: ${error.message}`
        );

        return false;
    }
}


// ==========================================
// DISPLAY HISTORY STATUS
// ==========================================

function showHistoryMessage(historyBody, text) {

    const row = document.createElement("tr");

    const cell = document.createElement("td");

    cell.colSpan = 6;

    cell.textContent = text;

    row.appendChild(cell);

    historyBody.appendChild(row);
}


// ==========================================
// HELPER: SET TEXT
// ==========================================

function setText(id, value) {

    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}


// ==========================================
// HELPER: FORMAT NUMBER
// ==========================================

function formatNumber(value) {

    if (
        value === null ||
        value === undefined ||
        value === "" ||
        !Number.isFinite(Number(value))
    ) {
        return "--";
    }

    return Number(value).toFixed(1);
}


// ==========================================
// HELPER: FORMAT DATE
// ==========================================

function formatDate(dateString) {

    const date = new Date(
        `${dateString}T00:00:00`
    );

    if (Number.isNaN(date.getTime())) {
        return "--";
    }

    return date.toLocaleDateString(
        "en-US",
        {
            day: "numeric",
            month: "short",
            year: "numeric"
        }
    );
}


// ==========================================
// START
// ==========================================

document.addEventListener(
    "DOMContentLoaded",
    async () => {

        initializeObservationForm();

        await Promise.all([
            loadPatient(),
            loadObservations()
        ]);
    }
);