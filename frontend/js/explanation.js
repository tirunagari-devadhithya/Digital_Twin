const API_BASE = "http://127.0.0.1:5000";

const patientId = requirePatient();


// ==========================================
// LOAD EXPLANATION
// ==========================================

async function loadExplanation() {

    if (!patientId) {
        return;
    }

    try {

        // -----------------------------------------
        // Get model prediction
        // -----------------------------------------

        const predictionResponse = await fetch(
            `${API_BASE}/api/prediction/${encodeURIComponent(patientId)}`
        );

        if (!predictionResponse.ok) {

            throw new Error(
                "Failed to load prediction"
            );

        }

        const prediction =
            await predictionResponse.json();


        // -----------------------------------------
        // Get SHAP explanation
        // -----------------------------------------

        const explanationResponse = await fetch(
            `${API_BASE}/api/explanation/${encodeURIComponent(patientId)}`
        );

        if (!explanationResponse.ok) {

            throw new Error(
                "Failed to load explanation"
            );

        }

        const explanation =
            await explanationResponse.json();


        console.log(
            "Prediction:",
            prediction
        );

        console.log(
            "SHAP explanation:",
            explanation
        );


        updatePrediction(prediction);

        updateShapValues(
            explanation.shap_values
        );


    } catch (error) {

        console.error(
            "Explanation loading error:",
            error
        );

    }

}


// ==========================================
// UPDATE PREDICTION
// ==========================================

function updatePrediction(prediction) {

    const element =
        document.getElementById(
            "forecastProbability"
        );

    if (!element) {
        return;
    }


    element.textContent =
        Number(
            prediction.risk_percentage
        ).toFixed(4) + "%";

}


// ==========================================
// UPDATE SHAP VALUES
// ==========================================

function updateShapValues(shap) {

    updateShap(
        "shapAdaptiveDeltaBmi",
        shap.adaptive_delta_bmi
    );

    updateShap(
        "shapAdaptiveBmi",
        shap.adaptive_bmi
    );

    updateShap(
        "shapAdaptiveHdl",
        shap.adaptive_hdl
    );

    updateShap(
        "shapAdaptiveLdl",
        shap.adaptive_ldl
    );

    updateShap(
        "shapAdaptiveDeltaLdl",
        shap.adaptive_delta_ldl
    );

    updateShap(
        "shapAdaptiveDeltaTriglycerides",
        shap.adaptive_delta_triglycerides
    );

    updateShap(
        "shapAdaptiveTotalCholesterol",
        shap.adaptive_total_cholesterol
    );

    updateShap(
        "shapAdaptiveTriglycerides",
        shap.adaptive_triglycerides
    );

    updateShap(
        "shapAdaptiveDeltaTotalCholesterol",
        shap.adaptive_delta_total_cholesterol
    );

    updateShap(
        "shapAdaptiveDeltaHdl",
        shap.adaptive_delta_hdl
    );

}


// ==========================================
// UPDATE INDIVIDUAL SHAP VALUE
// ==========================================

function updateShap(id, value) {

    const element =
        document.getElementById(id);

    if (!element) {
        return;
    }


    const number =
        Number(value);


    if (Number.isNaN(number)) {

        element.textContent = "--";

        return;
    }


    const sign =
        number >= 0 ? "+" : "−";


    element.textContent =
        sign +
        Math.abs(number).toFixed(2);


    // -----------------------------------------
    // Positive / negative styling
    // -----------------------------------------

    element.classList.remove(
        "positive",
        "negative"
    );


    element.classList.add(
        number >= 0
            ? "positive"
            : "negative"
    );


    // -----------------------------------------
    // Update impact bar
    // -----------------------------------------

    updateImpactBar(
        element,
        Math.abs(number)
    );

}


// ==========================================
// UPDATE IMPACT BAR
// ==========================================

function updateImpactBar(
    valueElement,
    absoluteValue
) {

    const featureRow =
        valueElement.closest(
            ".feature-row"
        );

    if (!featureRow) {
        return;
    }


    const bar =
        featureRow.querySelector(
            ".impact-negative, .impact-positive"
        );

    if (!bar) {
        return;
    }


    // Maximum displayed contribution
    // is normalized to 5.35

    const maxValue = 5.35;


    let percentage =
        (absoluteValue / maxValue) * 100;


    percentage =
        Math.min(
            percentage,
            100
        );


    bar.style.width =
        `${percentage}%`;


    bar.classList.remove(
        "impact-negative",
        "impact-positive"
    );


    const numericValue =
        Number(
            valueElement.textContent
                .replace("−", "-")
                .replace("+", "")
        );


    if (numericValue >= 0) {

        bar.classList.add(
            "impact-positive"
        );

    } else {

        bar.classList.add(
            "impact-negative"
        );

    }

}


// ==========================================
// START
// ==========================================

document.addEventListener(
    "DOMContentLoaded",
    loadExplanation
);