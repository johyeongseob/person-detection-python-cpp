import { PersonDetector } from "./detector.js";

// Served from the repository root during development.
const MODEL_URL = "../models/yolo11n/yolo11n.onnx";
const REFERENCE_URL = "../outputs/browser-demo/cpp_reference.json";

// A browser box matches a C++ box when their IoU is at least MATCH_IOU.
// The C++ program prints four decimals, so differences below about 1e-4
// cannot be seen; the tolerances leave room for that rounding and for small
// floating-point differences between backends.
const MATCH_IOU = 0.5;
const CONFIDENCE_TOLERANCE = 0.001;
const COORDINATE_TOLERANCE_PX = 0.5;

const backendSelect = document.getElementById("backend");
const runButton = document.getElementById("run");
const status = document.getElementById("status");
const table = document.getElementById("results");

const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", { willReadFrequently: true });

async function loadPixels(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

function iou(a, b) {
  const left = Math.max(a.x, b.x);
  const top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

// Greedy one-to-one matching, highest IoU first.
function compare(reference, browser) {
  const pairs = [];
  reference.forEach((a, i) => browser.forEach((b, j) => {
    const overlap = iou(a, b);
    if (overlap >= MATCH_IOU) {
      pairs.push({ i, j, overlap });
    }
  }));
  pairs.sort((p, q) => q.overlap - p.overlap);
  const usedReference = new Set();
  const usedBrowser = new Set();
  let confidenceDiff = 0;
  let coordinateDiff = 0;
  for (const { i, j } of pairs) {
    if (usedReference.has(i) || usedBrowser.has(j)) {
      continue;
    }
    usedReference.add(i);
    usedBrowser.add(j);
    const a = reference[i];
    const b = browser[j];
    confidenceDiff = Math.max(confidenceDiff, Math.abs(a.confidence - b.confidence));
    coordinateDiff = Math.max(
      coordinateDiff,
      ...["x", "y", "width", "height"].map((key) => Math.abs(a[key] - b[key])));
  }
  const matched = usedReference.size;
  const passed =
    reference.length === browser.length &&
    matched === reference.length &&
    confidenceDiff <= CONFIDENCE_TOLERANCE &&
    coordinateDiff <= COORDINATE_TOLERANCE_PX;
  return { matched, confidenceDiff, coordinateDiff, passed };
}

function renderTable(rows) {
  const header = ["Image", "C++", "Browser", "Matched", "Max score diff", "Max box diff (px)", "Result"];
  const headRow = document.createElement("tr");
  for (const label of header) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headRow.append(cell);
  }
  const bodyRows = rows.map((row) => {
    const tr = document.createElement("tr");
    const values = [
      row.image.split("/").pop(),
      row.reference,
      row.browser,
      row.matched,
      row.confidenceDiff.toFixed(4),
      row.coordinateDiff.toFixed(3),
      row.passed ? "OK" : "DIFFERENT",
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tr.append(cell);
    }
    if (!row.passed) {
      tr.className = "failed";
    }
    return tr;
  });
  table.replaceChildren(headRow, ...bodyRows);
}

async function runCheck() {
  runButton.disabled = true;
  backendSelect.disabled = true;
  table.replaceChildren();
  let detector = null;
  try {
    status.textContent = "Loading the C++ reference...";
    const response = await fetch(REFERENCE_URL);
    if (!response.ok) {
      throw new Error(
        "C++ reference not found. Run evaluation/create_browser_demo_reference.py first.");
    }
    const reference = await response.json();

    status.textContent = "Loading the model...";
    detector = await PersonDetector.create(MODEL_URL, backendSelect.value);

    const rows = [];
    for (const [index, item] of reference.images.entries()) {
      status.textContent = `Checking image ${index + 1} of ${reference.images.length}...`;
      const pixels = await loadPixels(`../${item.image}`);
      const { detections } = await detector.detect(pixels);
      rows.push({
        image: item.image,
        reference: item.detections.length,
        browser: detections.length,
        ...compare(item.detections, detections),
      });
    }
    renderTable(rows);

    const summary = {
      backend: detector.executionProvider,
      images: rows.length,
      passedImages: rows.filter((row) => row.passed).length,
      referenceBoxes: rows.reduce((sum, row) => sum + row.reference, 0),
      browserBoxes: rows.reduce((sum, row) => sum + row.browser, 0),
      matchedBoxes: rows.reduce((sum, row) => sum + row.matched, 0),
      maxConfidenceDiff: Math.max(0, ...rows.map((row) => row.confidenceDiff)),
      maxCoordinateDiffPx: Math.max(0, ...rows.map((row) => row.coordinateDiff)),
    };
    // Exposed for automated runs.
    window.comparison = { summary, rows };
    status.textContent =
      `${summary.passedImages} of ${summary.images} images match ` +
      `(${summary.backend === "webgpu" ? "WebGPU" : "WASM"}): ` +
      `${summary.matchedBoxes} of ${summary.referenceBoxes} C++ boxes matched, ` +
      `${summary.browserBoxes} browser boxes, ` +
      `max score diff ${summary.maxConfidenceDiff.toFixed(4)}, ` +
      `max box diff ${summary.maxCoordinateDiffPx.toFixed(3)} px`;
  } catch (error) {
    status.textContent = `Error: ${error.message}`;
  } finally {
    if (detector) {
      await detector.release();
    }
    runButton.disabled = false;
    backendSelect.disabled = false;
  }
}

runButton.addEventListener("click", runCheck);
