const imageInput = document.getElementById("imageInput");
const browseButton = document.getElementById("browseButton");
const confidenceInput = document.getElementById("confidenceInput");
const thresholdValue = document.getElementById("thresholdValue");
const runButton = document.getElementById("runButton");
const dropZone = document.getElementById("dropZone");
const fileName = document.getElementById("fileName");
const originalImage = document.getElementById("originalImage");
const resultImage = document.getElementById("resultImage");
const originalEmpty = document.getElementById("originalEmpty");
const resultEmpty = document.getElementById("resultEmpty");
const imageMeta = document.getElementById("imageMeta");
const resultMeta = document.getElementById("resultMeta");
const summaryStack = document.getElementById("summaryStack");
const countBadge = document.getElementById("countBadge");
const statusPill = document.getElementById("statusPill");

let selectedFile = null;

function setStatus(text, mode = "") {
  statusPill.textContent = text;
  statusPill.className = `status-pill ${mode}`.trim();
}

function showImage(img, empty, src) {
  img.src = src;
  img.style.display = "block";
  empty.style.display = "none";
}

function resetResult() {
  resultImage.removeAttribute("src");
  resultImage.style.display = "none";
  resultEmpty.style.display = "block";
  resultMeta.textContent = "Waiting for inference";
  countBadge.textContent = "0 objects";
  summaryStack.innerHTML = '<div class="summary-empty">No detections yet.</div>';
}

function setSelectedFile(file) {
  if (!file) return;
  selectedFile = file;
  fileName.textContent = file.name;
  imageMeta.textContent = file.name;
  setStatus("Image loaded");
  resetResult();

  const reader = new FileReader();
  reader.onload = () => showImage(originalImage, originalEmpty, reader.result);
  reader.readAsDataURL(file);
}

confidenceInput.addEventListener("input", () => {
  thresholdValue.textContent = Number(confidenceInput.value).toFixed(2);
});

imageInput.addEventListener("change", () => {
  setSelectedFile(imageInput.files[0]);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  setSelectedFile(event.dataTransfer.files[0]);
});

runButton.addEventListener("click", async () => {
  if (!selectedFile) {
    setStatus("Select image", "error");
    return;
  }

  setStatus("Running", "running");
  runButton.disabled = true;
  runButton.textContent = "Running...";

  const form = new FormData();
  form.append("image", selectedFile);
  form.append("confidence", confidenceInput.value);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: form,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    showImage(originalImage, originalEmpty, data.original);
    showImage(resultImage, resultEmpty, data.annotated);
    imageMeta.textContent = `${data.filename} | ${data.width} x ${data.height}`;
    resultMeta.textContent = `Threshold ${Number(data.confidence).toFixed(2)}`;
    countBadge.textContent = `${data.count} object${data.count === 1 ? "" : "s"}`;
    renderDetections(data.detections);
    setStatus(data.count > 0 ? "Detected" : "No detection", data.count > 0 ? "detected" : "");
  } catch (error) {
    setStatus("Error", "error");
    summaryStack.innerHTML = `<div class="summary-empty">${error.message}</div>`;
  } finally {
    runButton.disabled = false;
    runButton.textContent = "Run Detection";
  }
});

function renderDetections(detections) {
  if (!detections.length) {
    summaryStack.innerHTML = '<div class="summary-empty">No objects were detected at this threshold.</div>';
    return;
  }

  summaryStack.innerHTML = detections.map((detection, index) => {
    const confidencePct = Math.round(detection.confidence * 100);
    const box = detection.box.map((value) => Math.round(value)).join(", ");
    return `
      <div class="detection-item">
        <div class="detection-top">
          <div class="detection-name">
            <span class="class-dot" style="background:${detection.color}"></span>
            <span>${index + 1}. ${detection.class_name}</span>
          </div>
          <div class="confidence">${confidencePct}%</div>
        </div>
        <div class="confidence-bar">
          <div class="confidence-fill" style="width:${confidencePct}%; background:${detection.color}"></div>
        </div>
        <div class="box-values">Box: [${box}]</div>
      </div>
    `;
  }).join("");
}
