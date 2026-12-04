/* =====================================================
   MYHEALTH TWIN
   Patient Login
   ===================================================== */

const API_BASE = "http://127.0.0.1:5000";

const loginForm = document.getElementById("loginForm");

const patientId = document.getElementById("patientId");
const accessCode = document.getElementById("accessCode");

const patientError = document.getElementById("patientError");
const codeError = document.getElementById("codeError");

const formMessage = document.getElementById("formMessage");

const demoButton = document.getElementById("demoButton");


/* =====================================================
   LOGIN
   ===================================================== */

loginForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    clearMessages();

    const patient = patientId.value.trim();
    const code = accessCode.value.trim();


    /* ---------------------------------------------
       Basic validation
       --------------------------------------------- */

    let valid = true;

    if (patient === "") {

        patientError.textContent =
            "Please enter your patient ID.";

        valid = false;
    }

    if (code === "") {

        codeError.textContent =
            "Please enter your access code.";

        valid = false;
    }

    if (!valid) {
        return;
    }


    /* ---------------------------------------------
       Check patient against backend
       --------------------------------------------- */

    formMessage.textContent =
        "Checking your patient workspace...";

    formMessage.style.color = "#55786d";


    try {

        const response = await fetch(
            `${API_BASE}/api/patients/${encodeURIComponent(patient)}`
        );


        /* -----------------------------------------
           Patient does not exist
           ----------------------------------------- */

        if (!response.ok) {

            if (response.status === 404) {

                patientError.textContent =
                    "Patient ID not found.";

            } else {

                formMessage.textContent =
                    "Unable to connect to the health service.";

                formMessage.style.color = "#a05a5a";
            }

            return;
        }


        /* -----------------------------------------
           Patient exists
           ----------------------------------------- */

        const patientData = await response.json();

        console.log("Patient verified:", patientData);


        /* -----------------------------------------
           Store active patient
           ----------------------------------------- */

        setCurrentPatient(patient);


        formMessage.textContent =
            "Patient verified. Opening your health workspace...";

        formMessage.style.color =
            "#55786d";


        /* -----------------------------------------
           Open dashboard
           ----------------------------------------- */

        setTimeout(function () {

            window.location.href =
                "dashboard.html";

        }, 500);

    }

    catch (error) {

        console.error("Login error:", error);

        formMessage.textContent =
            "Cannot connect to the Digital Twin backend.";

        formMessage.style.color =
            "#a05a5a";
    }

});


/* =====================================================
   DEMO BUTTON
   ===================================================== */

/*
   The old prototype stored:

       DEMO-001

   That is not a real patient in our dataset.

   We are intentionally not assigning a hardcoded
   patient here because the application is becoming
   patient-dynamic.
*/

if (demoButton) {

    demoButton.addEventListener("click", function () {

        clearMessages();

        formMessage.textContent =
            "Demo patient selection is disabled. Enter a valid Patient ID.";

        formMessage.style.color =
            "#55786d";

    });

}


/* =====================================================
   CLEAR MESSAGES
   ===================================================== */

function clearMessages() {

    patientError.textContent = "";

    codeError.textContent = "";

    formMessage.textContent = "";

}