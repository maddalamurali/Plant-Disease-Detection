
const API_URL = "/api/predict";

const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const imagePreview = document.getElementById("imagePreview");
const uploadPlaceholder = document.getElementById("uploadPlaceholder");
const predictBtn = document.getElementById("predictBtn");
const errorMessage = document.getElementById("errorMessage");

let selectedFile = null;

let history = JSON.parse(
    localStorage.getItem("plantHistory") || "[]"
);


// ---------------------------------------
// IMAGE SELECTION
// ---------------------------------------

imageInput.addEventListener("change", function () {

    const file = this.files[0];

    if (file) {
        handleFile(file);
    }

});


function handleFile(file) {

    errorMessage.textContent = "";

    if (!["image/jpeg", "image/png"].includes(file.type)) {
        errorMessage.textContent =
            "Please select a JPG or PNG image.";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        errorMessage.textContent =
            "Image must be smaller than 10 MB.";
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = function (event) {

        imagePreview.src = event.target.result;

        imagePreview.classList.remove("hidden");

        uploadPlaceholder.classList.add("hidden");

    };

    reader.readAsDataURL(file);

}


// ---------------------------------------
// DRAG AND DROP
// ---------------------------------------

uploadArea.addEventListener("dragover", event => {

    event.preventDefault();

    uploadArea.classList.add("dragover");

});

uploadArea.addEventListener("dragleave", () => {

    uploadArea.classList.remove("dragover");

});

uploadArea.addEventListener("drop", event => {

    event.preventDefault();

    uploadArea.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    if (file) {
        handleFile(file);
    }

});


// ---------------------------------------
// PREDICT DISEASE
// ---------------------------------------

async function predictDisease() {

    errorMessage.textContent = "";

    if (!selectedFile) {

        errorMessage.textContent =
            "Please upload a plant leaf image first.";

        return;

    }

    predictBtn.disabled = true;

    predictBtn.textContent = "Analyzing Image...";

    const formData = new FormData();

    formData.append("file", selectedFile);

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction failed."
            );
        }

        displayResult(data);

        const record = {

            prediction: data.prediction,

            status: data.status,

            confidence: data.confidence,

            time: new Date().toLocaleString()

        };

        history.unshift(record);

        history = history.slice(0, 100);

        localStorage.setItem(
            "plantHistory",
            JSON.stringify(history)
        );

        updateDashboard();

    } catch (error) {

        errorMessage.textContent =
            error.message || "Unable to connect to server.";

    } finally {

        predictBtn.disabled = false;

        predictBtn.textContent = "Analyze Plant →";

    }

}


// ---------------------------------------
// DISPLAY PREDICTION
// ---------------------------------------

function displayResult(data) {

    document.getElementById("emptyResult")
        .classList.add("hidden");

    document.getElementById("resultContent")
        .classList.remove("hidden");

    const status = document.getElementById("resultStatus");

    status.textContent = data.status;

    status.classList.toggle(
        "disease",
        data.status !== "Healthy"
    );

    document.getElementById("diseaseName")
        .textContent = data.prediction.replaceAll("___", " - ").replaceAll("_", " ");

    document.getElementById("confidenceValue")
        .textContent = `${data.confidence}%`;

    document.getElementById("confidenceBar")
        .style.width = `${data.confidence}%`;

    document.getElementById("description")
        .textContent = data.description;

    document.getElementById("recommendation")
        .textContent = data.recommendation;

    const topContainer = document.getElementById("topPredictions");

    topContainer.innerHTML = "";

    data.top_predictions.forEach(item => {

        const row = document.createElement("div");

        row.className = "top-item";

        const name = document.createElement("span");

        name.textContent = item.disease
            .replaceAll("___", " - ")
            .replaceAll("_", " ");

        const score = document.createElement("strong");

        score.textContent = `${item.confidence}%`;

        row.append(name, score);

        topContainer.appendChild(row);

    });

}


// ---------------------------------------
// UPDATE STATISTICS
// ---------------------------------------

function updateDashboard() {

    const healthy = history.filter(
        item => item.prediction.toLowerCase().includes("healthy")
    ).length;

    const diseased = history.length - healthy;

    document.getElementById("totalCount").textContent =
        history.length;

    document.getElementById("healthyCount").textContent =
        healthy;

    document.getElementById("diseaseCount").textContent =
        diseased;

    renderHistory();

}


// ---------------------------------------
// RENDER HISTORY
// ---------------------------------------

function renderHistory() {

    const table = document.getElementById("historyTable");

    if (history.length === 0) {

        table.innerHTML = `
            <tr>
                <td colspan="4" class="no-data">
                    No predictions yet.
                </td>
            </tr>
        `;

        return;

    }

    table.innerHTML = "";

    history.forEach(item => {

        const row = document.createElement("tr");

        const nameCell = document.createElement("td");

        nameCell.textContent = item.prediction
            .replaceAll("___", " - ")
            .replaceAll("_", " ");

        const statusCell = document.createElement("td");

        statusCell.textContent = item.status;

        const confidenceCell = document.createElement("td");

        confidenceCell.textContent = `${item.confidence}%`;

        const timeCell = document.createElement("td");

        timeCell.textContent = item.time;

        row.append(
            nameCell,
            statusCell,
            confidenceCell,
            timeCell
        );

        table.appendChild(row);

    });

}


// ---------------------------------------
// RESET UPLOAD
// ---------------------------------------

function resetUpload() {

    selectedFile = null;

    imageInput.value = "";

    imagePreview.src = "";

    imagePreview.classList.add("hidden");

    uploadPlaceholder.classList.remove("hidden");

    errorMessage.textContent = "";

}


// ---------------------------------------
// CLEAR HISTORY
// ---------------------------------------

function clearHistory() {

    if (!confirm("Clear all prediction history?")) {
        return;
    }

    history = [];

    localStorage.removeItem("plantHistory");

    updateDashboard();

}


// ---------------------------------------
// INITIALIZE
// ---------------------------------------

updateDashboard();
