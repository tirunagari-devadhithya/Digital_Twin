const API_BASE = "http://127.0.0.1:5000";

const patientId = requirePatient();


// =====================================================
// DOM ELEMENTS
// =====================================================

const bmiSlider =
    document.getElementById("bmiSlider");

const cholesterolSlider =
    document.getElementById("cholesterolSlider");

const triglyceridesSlider =
    document.getElementById("triglyceridesSlider");


const bmiDisplay =
    document.getElementById("bmiDisplay");

const cholesterolDisplay =
    document.getElementById("cholesterolDisplay");

const triglyceridesDisplay =
    document.getElementById("triglyceridesDisplay");


const riskValue =
    document.getElementById("riskValue");

const riskChange =
    document.getElementById("riskChange");

const riskBar =
    document.getElementById("riskBar");

const resultDescription =
    document.getElementById("resultDescription");


const resetButton =
    document.getElementById("resetSimulation");


const baselineBMI =
    document.getElementById("baselineBMI");

const baselineCholesterol =
    document.getElementById("baselineCholesterol");

const baselineTriglycerides =
    document.getElementById("baselineTriglycerides");


const compareBMI =
    document.getElementById("compareBMI");

const compareCholesterol =
    document.getElementById("compareCholesterol");

const compareTriglycerides =
    document.getElementById("compareTriglycerides");


// =====================================================
// STATE
// =====================================================

let baselineState = null;

let simulationTimer = null;


// =====================================================
// LOAD CURRENT DIGITAL TWIN STATE
// =====================================================

async function loadCurrentState() {

    if (!patientId) {
        return;
    }
    
    try {

        const response = await fetch(
            `${API_BASE}/api/simulation/state/${encodeURIComponent(patientId)}`
        );


        if (!response.ok) {

            throw new Error(
                "Failed to load Digital Twin state"
            );

        }


        const patient =
            await response.json();


        console.log(
            "Digital Twin state:",
            patient
        );


        baselineState = {

            bmi:
                Number(
                    patient.state.bmi
                ),

            total_cholesterol:
                Number(
                    patient.state.total_cholesterol
                ),

            triglycerides:
                Number(
                    patient.state.triglycerides
                )

        };


        initializeSimulation();


    } catch (error) {

        console.error(
            "State loading error:",
            error
        );


        showError(
            "Unable to load the current Digital Twin state."
        );

    }

}


// =====================================================
// INITIALIZE SIMULATION
// =====================================================

function initializeSimulation() {

    if (!baselineState) {
        return;
    }


    // ---------------------------------------------
    // Set sliders to actual Digital Twin values
    // ---------------------------------------------

    bmiSlider.value =
        baselineState.bmi;

    cholesterolSlider.value =
        baselineState.total_cholesterol;

    triglyceridesSlider.value =
        baselineState.triglycerides;


    // ---------------------------------------------
    // Update displayed values
    // ---------------------------------------------

    updateSliderDisplays();


    // ---------------------------------------------
    // Display baseline values
    // ---------------------------------------------

    baselineBMI.textContent =
        formatNumber(
            baselineState.bmi
        );

    baselineCholesterol.textContent =
        formatNumber(
            baselineState.total_cholesterol
        );

    baselineTriglycerides.textContent =
        formatNumber(
            baselineState.triglycerides
        );


    // ---------------------------------------------
    // Initial scenario = baseline
    // ---------------------------------------------

    compareBMI.textContent =
        formatNumber(
            baselineState.bmi
        );

    compareCholesterol.textContent =
        formatNumber(
            baselineState.total_cholesterol
        );

    compareTriglycerides.textContent =
        formatNumber(
            baselineState.triglycerides
        );


    // ---------------------------------------------
    // Calculate initial baseline prediction
    // ---------------------------------------------

    runSimulation();

}


// =====================================================
// UPDATE SLIDER DISPLAY
// =====================================================

function updateSliderDisplays() {

    bmiDisplay.textContent =
        Number(
            bmiSlider.value
        ).toFixed(2);


    cholesterolDisplay.textContent =
        Number(
            cholesterolSlider.value
        ).toFixed(2);


    triglyceridesDisplay.textContent =
        Number(
            triglyceridesSlider.value
        ).toFixed(2);

}


// =====================================================
// RUN WHAT-IF SIMULATION
// =====================================================

async function runSimulation() {

    if (!baselineState) {
        return;
    }


    const bmi =
        Number(
            bmiSlider.value
        );


    const totalCholesterol =
        Number(
            cholesterolSlider.value
        );


    const triglycerides =
        Number(
            triglyceridesSlider.value
        );


    // ---------------------------------------------
    // Update comparison immediately
    // ---------------------------------------------

    compareBMI.textContent =
        bmi.toFixed(2);

    compareCholesterol.textContent =
        totalCholesterol.toFixed(2);

    compareTriglycerides.textContent =
        triglycerides.toFixed(2);


    // ---------------------------------------------
    // Loading state
    // ---------------------------------------------

    riskValue.textContent =
        "Calculating...";


    riskChange.textContent =
        "--";


    riskChange.className =
        "neutral";


    resultDescription.textContent =
        "Running the Digital Twin + XGBoost model...";


    try {

        const response = await fetch(

            `${API_BASE}/api/simulation/${encodeURIComponent(patientId)}`,

            {

                method: "POST",

                headers: {

                    "Content-Type":
                        "application/json"

                },

                body: JSON.stringify({

                    bmi:
                        bmi,

                    total_cholesterol:
                        totalCholesterol,

                    triglycerides:
                        triglycerides

                })

            }

        );


        if (!response.ok) {

            throw new Error(
                "Simulation request failed"
            );

        }


        const result =
            await response.json();


        console.log(
            "Simulation result:",
            result
        );


        updateResult(result);


    } catch (error) {

        console.error(
            "Simulation error:",
            error
        );


        showError(
            "Unable to calculate the simulated scenario."
        );

    }

}


// =====================================================
// UPDATE RESULT
// =====================================================

function updateResult(result) {

    const scenario =
        result.scenario;

    const change =
        result.change;


    // ---------------------------------------------
    // Estimated probability
    // ---------------------------------------------

    riskValue.textContent =
        formatPercentage(
            scenario.risk_percentage
        );


    // ---------------------------------------------
    // Change from baseline
    // ---------------------------------------------

    const changePoints =
        Number(
            change.percentage_points
        );


    if (
        Math.abs(changePoints) < 0.000001
    ) {

        riskChange.textContent =
            "0.0000 pp";

        riskChange.className =
            "neutral";

    }

    else if (
        changePoints > 0
    ) {

        riskChange.textContent =
            "+" +
            changePoints.toFixed(4) +
            " pp";

        riskChange.className =
            "positive";

    }

    else {

        riskChange.textContent =
            changePoints.toFixed(4) +
            " pp";

        riskChange.className =
            "negative";

    }


    // ---------------------------------------------
    // Risk bar
    // ---------------------------------------------

    updateRiskBar(
        scenario.risk_percentage
    );


    // ---------------------------------------------
    // Description
    // ---------------------------------------------

    updateDescription(
        changePoints
    );

}


// =====================================================
// UPDATE RISK BAR
// =====================================================

function updateRiskBar(
    riskPercentage
) {

    let width =
        Number(
            riskPercentage
        );


    if (Number.isNaN(width)) {

        width = 0;

    }


    width =
        Math.max(
            0,
            Math.min(
                width,
                100
            )
        );


    riskBar.style.width =
        `${width}%`;

}


// =====================================================
// RESULT DESCRIPTION
// =====================================================

function updateDescription(
    changePoints
) {

    if (
        Math.abs(changePoints) < 0.000001
    ) {

        resultDescription.textContent =
            "The simulated state is the same as the current Digital Twin state.";

        return;

    }


    if (changePoints > 0) {

        resultDescription.textContent =
            "In this hypothetical scenario, the model produces a higher estimated probability than the baseline state.";

        return;

    }


    resultDescription.textContent =
        "In this hypothetical scenario, the model produces a lower estimated probability than the baseline state.";

}


// =====================================================
// RESET SIMULATION
// =====================================================

function resetSimulation() {

    if (!baselineState) {
        return;
    }


    bmiSlider.value =
        baselineState.bmi;

    cholesterolSlider.value =
        baselineState.total_cholesterol;

    triglyceridesSlider.value =
        baselineState.triglycerides;


    updateSliderDisplays();


    compareBMI.textContent =
        formatNumber(
            baselineState.bmi
        );

    compareCholesterol.textContent =
        formatNumber(
            baselineState.total_cholesterol
        );

    compareTriglycerides.textContent =
        formatNumber(
            baselineState.triglycerides
        );


    runSimulation();

}


// =====================================================
// ERROR DISPLAY
// =====================================================

function showError(message) {

    riskValue.textContent =
        "--";


    riskChange.textContent =
        "--";


    riskChange.className =
        "neutral";


    riskBar.style.width =
        "0%";


    resultDescription.textContent =
        message;

}


// =====================================================
// FORMATTING
// =====================================================

function formatNumber(value) {

    const number =
        Number(value);


    if (
        Number.isNaN(number)
    ) {

        return "--";

    }


    return number.toFixed(2);

}


function formatPercentage(value) {

    const number =
        Number(value);


    if (
        Number.isNaN(number)
    ) {

        return "--";

    }


    /*
     * Very small probabilities need
     * more decimal places.
     */

    if (
        Math.abs(number) < 0.01
    ) {

        return number.toFixed(4) + "%";

    }


    return number.toFixed(2) + "%";

}


// =====================================================
// SLIDER HANDLER
// =====================================================

function handleSliderChange() {

    updateSliderDisplays();


    clearTimeout(
        simulationTimer
    );


    /*
     * Wait 200 ms before sending the request.
     * This prevents excessive API calls while
     * the user is dragging a slider.
     */

    simulationTimer =
        setTimeout(
            runSimulation,
            200
        );

}


// =====================================================
// EVENT LISTENERS
// =====================================================

bmiSlider.addEventListener(
    "input",
    handleSliderChange
);


cholesterolSlider.addEventListener(
    "input",
    handleSliderChange
);


triglyceridesSlider.addEventListener(
    "input",
    handleSliderChange
);


resetButton.addEventListener(
    "click",
    resetSimulation
);


// =====================================================
// START
// =====================================================

document.addEventListener(
    "DOMContentLoaded",
    loadCurrentState
);