const API_BASE = "http://127.0.0.1:5000";

// Get patient selected during login
const patientId = requirePatient();

// ==========================================
// HELPER: UPDATE HTML ELEMENT
// ==========================================

function updateText(id, value) {
    const element = document.getElementById(id);

    if (element && value !== null && value !== undefined) {
        element.textContent = value;
    }
}

// ==========================================
// LOAD PATIENT STATE
// ==========================================

async function loadPatient() {
    try {
        const response = await fetch(
            `${API_BASE}/api/patients/${encodeURIComponent(patientId)}`
        );

        if (!response.ok) {
            throw new Error(`Patient request failed: ${response.status}`);
        }

        const patient = await response.json();

        updatePatientState(patient);

    } catch (error) {
        console.error("Patient loading error:", error);
    }
}

// ==========================================
// UPDATE PATIENT STATE
// ==========================================

function updatePatientState(patient) {

    if (!patient || !patient.state) {
        console.error("Invalid patient response:", patient);
        return;
    }

    const state = patient.state;

    // Patient header
    updateText("patientName", "Patient");
    updateText("patientIdDisplay", patient.patient_id);

    const avatar = document.getElementById("patientAvatar");

    if (avatar && patient.patient_id) {
        avatar.textContent = patient.patient_id.charAt(0).toUpperCase();
    }

    // Current patient state
    updateText("bmiValue", Number(state.bmi).toFixed(1));

    // Measurement cards
    updateText("metricBMI", Number(state.bmi).toFixed(1));

    updateText(
        "metricCholesterol",
        Number(state.total_cholesterol).toFixed(1)
    );

    updateText(
        "metricHDL",
        Number(state.hdl).toFixed(1)
    );

    updateText(
        "metricLDL",
        Number(state.ldl).toFixed(1)
    );

    updateText(
        "metricTriglycerides",
        Number(state.triglycerides).toFixed(1)
    );

    // Last updated date
    if (patient.date) {
        const [year, month, day] = patient.date.split("-");

        const formattedDate = new Date(
            Number(year),
            Number(month) - 1,
            Number(day)
        ).toLocaleDateString("en-GB", {
            day: "2-digit",
            month: "short",
            year: "numeric"
        });

        updateText("lastUpdated", formattedDate);
    }

    // Chart current BMI label
    updateText(
        "chartCurrentBMI",
        Number(state.bmi).toFixed(1)
    );
}

// ==========================================
// LOAD MODEL PREDICTION
// ==========================================

async function loadPrediction() {
    try {
        const response = await fetch(
            `${API_BASE}/api/prediction/${encodeURIComponent(patientId)}`
        );

        if (!response.ok) {
            throw new Error(`Prediction request failed: ${response.status}`);
        }

        const result = await response.json();

        updatePrediction(result);

    } catch (error) {
        console.error("Prediction loading error:", error);

        updateText("riskProbability", "Unavailable");
        updateText(
            "riskModelStatus",
            "Unable to load model prediction."
        );
    }
}

// ==========================================
// UPDATE FORECAST UI
// ==========================================

function updatePrediction(result) {

    if (!result || result.risk_probability === undefined) {
        console.error("Invalid prediction response:", result);

        updateText("riskProbability", "Unavailable");
        updateText("riskModelStatus", "Prediction data unavailable.");

        return;
    }

    const riskProbability = Number(result.risk_probability);

    if (!Number.isFinite(riskProbability)) {
        updateText("riskProbability", "Unavailable");
        updateText("riskModelStatus", "Invalid prediction value.");
        return;
    }

    // Convert probability fraction into percentage
    const riskPercentage = riskProbability * 100;

    updateText(
        "riskProbability",
        `${riskPercentage.toFixed(4)}%`
    );

    updateText(
        "riskModelStatus",
        "Experimental XGBoost model estimate"
    );
}

// ==========================================
// INITIALIZE DASHBOARD
// ==========================================

document.addEventListener("DOMContentLoaded", () => {

    if (!patientId) {
        return;
    }

    loadPatient();
    loadPrediction();

});

