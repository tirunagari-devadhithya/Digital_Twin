const API_BASE = "http://127.0.0.1:5000";

const patientId = requirePatient();


// =====================================================
// LOAD REAL TIMELINE
// =====================================================

async function loadTimeline() {

    if (!patientId) {
        return;
    }

    try {

        const response = await fetch(
           `${API_BASE}/api/patients/${encodeURIComponent(patientId)}/timeline`
        );

        if (!response.ok) {

            throw new Error(
                "Failed to load patient timeline"
            );

        }

        const result =
            await response.json();

        console.log(
            "Real timeline:",
            result
        );

        updateTimeline(result);

    } catch (error) {

        console.error(
            "Timeline loading error:",
            error
        );

    }

}


/* =====================================================
   UPDATE PAGE
===================================================== */

function updateTimeline(result) {

    const timeline = result.timeline;

    if (!timeline || timeline.length === 0) {

        console.warn(
            "No timeline data available"
        );

        return;
    }


    updateSummary(result);

    updateDateRange(timeline);

    updateJourneyEvents(timeline);

    updateTrendCards(timeline);

    updateTrendCharts(timeline);

}


/* =====================================================
   SUMMARY
===================================================== */

function updateSummary(result) {

    const count =
        document.querySelector(
            ".timeline-summary strong"
        );

    if (count) {

        count.textContent =
            result.total_states;
    }


    const description =
        document.querySelector(
            ".timeline-summary small"
        );

    if (description) {

        description.textContent =
            result.total_states === 1
                ? "recorded state"
                : "recorded states";
    }
}


/* =====================================================
   DATE RANGE
===================================================== */

function updateDateRange(timeline) {

    const range =
        document.querySelector(
            ".range-label"
        );

    if (!range) {
        return;
    }


    const first =
        timeline[0];

    const last =
        timeline[timeline.length - 1];


    range.textContent =
        `${formatMonth(first.date)} — ${formatMonth(last.date)}`;
}


/* =====================================================
   JOURNEY EVENTS
===================================================== */
function updateJourneyEvents(timeline) {

    const container =
        document.querySelector(".horizontal-journey");

    if (!container) {
        console.error("Journey events container not found");
        return;
    }

    // Preserve the journey connector
    const connector =
        container.querySelector(".journey-connector");

    // Remove old event cards only
    container.querySelectorAll(".journey-event").forEach(event => {
        event.remove();
    });

    timeline.forEach((state, index) => {

        const isFirst = index === 0;
        const isLast = index === timeline.length - 1;

        const event = document.createElement("div");

        event.className = "journey-event";

        if (isLast) {
            event.classList.add("current");
        }

        const type = isFirst
            ? "BASELINE"
            : isLast
                ? "CURRENT"
                : "UPDATE";

        const title = isFirst
            ? "First recorded state"
            : isLast
                ? "Current patient state"
                : "New measurements";

        const description = isFirst
            ? "Initial measurements establish the patient's longitudinal baseline."
            : isLast
                ? "This is the latest state available to the Digital Twin."
                : "New observations contribute to the updated patient state.";

        event.innerHTML = `
            <div class="event-point">
                <span></span>
            </div>

            <div class="event-date">
                ${formatMonth(state.date)}
            </div>

            <div class="event-card">

                <span class="event-type">${type}</span>

                <h3>${title}</h3>

                <div class="event-value">

                    <strong>
                        BMI ${formatNumber(state.bmi)}
                    </strong>

                    <span>
                        Total Cholesterol: ${formatNumber(state.total_cholesterol)}
                    </span>

                    <span>
                        HDL: ${formatNumber(state.hdl)}
                    </span>

                    <span>
                        LDL: ${formatNumber(state.ldl)}
                    </span>

                    <span>
                        Triglycerides: ${formatNumber(state.triglycerides)}
                    </span>

                </div>

                <p>${description}</p>

            </div>
        `;

        container.appendChild(event);

    });

    // Keep connector behind the event cards
    if (connector) {
        container.prepend(connector);
    }
}


/* =====================================================
   UPDATE TREND CARD VALUES
===================================================== */

function updateTrendCards(timeline) {

    const latest =
        timeline[timeline.length - 1];


    const cards =
        document.querySelectorAll(
            ".trend-card"
        );


    if (cards.length < 4) {
        return;
    }


    /* BMI */

    const bmi =
        cards[0].querySelector(
            ".trend-card-top strong"
        );

    if (bmi) {

        bmi.textContent =
            formatNumber(
                latest.bmi
            );
    }


    /* TOTAL CHOLESTEROL */

    const cholesterol =
        cards[1].querySelector(
            ".trend-card-top strong"
        );

    if (cholesterol) {

        cholesterol.textContent =
            formatNumber(
                latest.total_cholesterol
            );
    }


    /* HDL */

    const hdl =
        cards[2].querySelector(
            ".trend-card-top strong"
        );

    if (hdl) {

        hdl.textContent =
            formatNumber(
                latest.hdl
            );
    }


    /* TRIGLYCERIDES */

    const triglycerides =
        cards[3].querySelector(
            ".trend-card-top strong"
        );

    if (triglycerides) {

        triglycerides.textContent =
            formatNumber(
                latest.triglycerides
            );
    }
}


/* =====================================================
   GENERATE REAL SVG CHARTS
===================================================== */

function updateTrendCharts(timeline) {

    const cards =
        document.querySelectorAll(
            ".trend-card"
        );


    if (cards.length < 4) {
        return;
    }


    /* ---------------------------------------------
       BMI
    --------------------------------------------- */

    const bmiValues =
        timeline.map(
            item => item.bmi
        );

    drawChart(
        cards[0],
        bmiValues
    );


    /* ---------------------------------------------
       TOTAL CHOLESTEROL
    --------------------------------------------- */

    const cholesterolValues =
        timeline.map(
            item => item.total_cholesterol
        );

    drawChart(
        cards[1],
        cholesterolValues
    );


    /* ---------------------------------------------
       HDL
    --------------------------------------------- */

    const hdlValues =
        timeline.map(
            item => item.hdl
        );

    drawChart(
        cards[2],
        hdlValues
    );


    /* ---------------------------------------------
       TRIGLYCERIDES
    --------------------------------------------- */

    const triglycerideValues =
        timeline.map(
            item => item.triglycerides
        );

    drawChart(
        cards[3],
        triglycerideValues
    );
}


/* =====================================================
   DRAW SVG LINE
===================================================== */

function drawChart(card, values) {

    const svg =
        card.querySelector(
            ".mini-chart svg"
        );


    if (!svg || values.length === 0) {
        return;
    }


    const width = 300;

    const height = 90;

    const padding = 5;


    const validValues =
        values.filter(
            value =>
                value !== null &&
                value !== undefined &&
                !Number.isNaN(
                    Number(value)
                )
        );


    if (validValues.length === 0) {
        return;
    }


    const min =
        Math.min(...validValues);

    const max =
        Math.max(...validValues);


    const range =
        max - min || 1;


    const points =
        values
            .map(
                (value, index) => {

                    if (
                        value === null ||
                        value === undefined ||
                        Number.isNaN(
                            Number(value)
                        )
                    ) {

                        return null;
                    }


                    const x =
                        values.length === 1
                            ? width / 2
                            : (
                                index /
                                (values.length - 1)
                            ) *
                            width;


                    const y =
                        height -
                        padding -
                        (
                            (
                                Number(value) -
                                min
                            ) /
                            range
                        ) *
                        (
                            height -
                            padding * 2
                        );


                    return `${x},${y}`;

                }
            )
            .filter(Boolean)
            .join(" ");


    const polyline =
        svg.querySelector(
            "polyline"
        );


    const circle =
        svg.querySelector(
            "circle"
        );


    if (polyline) {

        polyline.setAttribute(
            "points",
            points
        );
    }


    if (circle) {

        const lastValue =
            validValues[
                validValues.length - 1
            ];


        const lastIndex =
            values.lastIndexOf(
                lastValue
            );


        const x =
            values.length === 1
                ? width / 2
                : (
                    lastIndex /
                    (values.length - 1)
                ) *
                width;


        const y =
            height -
            padding -
            (
                (
                    lastValue - min
                ) /
                range
            ) *
            (
                height -
                padding * 2
            );


        circle.setAttribute(
            "cx",
            x
        );

        circle.setAttribute(
            "cy",
            y
        );
    }
}


/* =====================================================
   FORMATTERS
===================================================== */

function formatNumber(value) {

    if (
        value === null ||
        value === undefined ||
        Number.isNaN(
            Number(value)
        )
    ) {

        return "--";
    }


    return Number(value).toFixed(1);
}


function formatMonth(dateString) {

    const date =
        new Date(dateString);


    return date.toLocaleDateString(
        "en-US",
        {
            month: "short",
            year: "numeric"
        }
    );
}


/* =====================================================
   START APPLICATION
===================================================== */

document.addEventListener(
    "DOMContentLoaded",
    loadTimeline
);