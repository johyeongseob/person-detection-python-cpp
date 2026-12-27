import { CONFIDENCE_THRESHOLD, PersonDetector } from "./detector.js";

// Created by scripts/prepare_browser_demo.sh.
const MODEL_URL = "assets/yolo11n.onnx";
const SAMPLE_VIDEO_URL = (name) => `assets/videos/${name}.mp4`;
const BOX_COLOR = "#2563eb";
const BACKEND_NAMES = { webgpu: "WebGPU", wasm: "WASM" };
// Frame times are averaged over this many frames; the panel refreshes this often.
const AVERAGE_FRAMES = 30;
const STATS_INTERVAL_MS = 250;
// How long the loop waits before checking again for a new video frame.
const IDLE_WAIT_MS = 4;

const sampleSelect = document.getElementById("sample");
const fileInput = document.getElementById("file");
const webcamButton = document.getElementById("webcam");
const switchCameraButton = document.getElementById("switch-camera");
const pauseButton = document.getElementById("pause");
const backendSelect = document.getElementById("backend");
const status = document.getElementById("status");
const stats = document.getElementById("stats");
const stage = document.getElementById("stage");
const video = document.getElementById("video");
// Shows the boxes over the playing video, or the image with its boxes.
const canvas = document.getElementById("canvas");
const context = canvas.getContext("2d");
// Off-screen copy of the frame being detected, read back as pixels.
const grabCanvas = document.createElement("canvas");
const grabContext = grabCanvas.getContext("2d", { willReadFrequently: true });

let detector = null;
let source = null; // { kind: "video" | "webcam" | "image", name, image? }
let objectUrl = null;
// Camera the webcam button opens: "user" (front) or "environment" (back).
let facingMode = "user";
let busy = false;
let lastFrameId = -1;
let generation = 0; // changes with the source; results for an old source are dropped
const frameTimes = [];
const completedAt = [];
let statsShownAt = 0;

// ---------- drawing ----------

function resizeCanvas(target, width, height) {
  if (target.width !== width || target.height !== height) {
    target.width = width;
    target.height = height;
  }
}

function drawDetections(detections) {
  const lineWidth = Math.max(2, Math.round(canvas.width / 400));
  const fontSize = Math.max(12, Math.round(canvas.width / 50));
  context.lineWidth = lineWidth;
  context.font = `${fontSize}px system-ui, sans-serif`;
  context.textBaseline = "top";
  for (const box of detections) {
    context.strokeStyle = BOX_COLOR;
    context.strokeRect(box.x, box.y, box.width, box.height);
    const label = `person ${box.confidence.toFixed(2)}`;
    const padding = 4;
    const labelWidth = context.measureText(label).width + 2 * padding;
    const labelHeight = fontSize + 2 * padding;
    const labelTop = Math.max(0, box.y - labelHeight);
    context.fillStyle = BOX_COLOR;
    context.fillRect(box.x, labelTop, labelWidth, labelHeight);
    context.fillStyle = "#ffffff";
    context.fillText(label, box.x + padding, labelTop + padding);
  }
}

// Each row is [label, value] or [label, value, className].
function showStats(rows) {
  stats.replaceChildren(...rows.map(([label, value, className]) => {
    const row = document.createElement("div");
    if (className) {
      row.className = className;
    }
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    row.append(term, detail);
    return row;
  }));
}

const ms = (value) => `${value.toFixed(1)} ms`;

// Video mode: the video plays at its own frame rate and the canvas lies over
// it with only boxes. Image mode: the canvas shows the image and its boxes.
function setStageMode(mode) {
  stage.dataset.mode = mode;
  stage.hidden = false;
}

// ---------- detection ----------

// Copies the source into the grab canvas and detects people in that copy.
async function detectPixels(drawable, width, height) {
  const start = performance.now();
  resizeCanvas(grabCanvas, width, height);
  grabContext.drawImage(drawable, 0, 0, width, height);
  const pixels = grabContext.getImageData(0, 0, width, height);
  const grabbed = performance.now();
  const result = await detector.detect(pixels);
  return { result, start, grabMs: grabbed - start };
}

async function detectImage() {
  const { image, name } = source;
  status.textContent = `Detecting people in ${name}...`;
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  const { result } = await detectPixels(image, width, height);
  setStageMode("image");
  resizeCanvas(canvas, width, height);
  context.drawImage(image, 0, 0, width, height);
  drawDetections(result.detections);

  status.textContent =
    `${result.detections.length} person(s) detected in ${name} ` +
    `(${BACKEND_NAMES[detector.executionProvider]}, ` +
    `confidence threshold ${CONFIDENCE_THRESHOLD})`;
  showStats([
    ["Preprocess", ms(result.times.preprocessMs)],
    ["Inference", ms(result.times.inferenceMs)],
    ["Postprocess", ms(result.times.postprocessMs)],
  ]);
  // Exposed for automated checks.
  window.lastResult = { image: name, backend: detector.executionProvider, ...result };
}

// ---------- video and webcam loop ----------

function recordFrame(frame) {
  frameTimes.push(frame.times);
  if (frameTimes.length > AVERAGE_FRAMES) {
    frameTimes.shift();
  }
  completedAt.push(frame.completedAt);
  while (completedAt.length && completedAt[0] < frame.completedAt - 1000) {
    completedAt.shift();
  }
  window.videoStats = { ...averageTimes(), fps: completedAt.length, detections: frame.detections.length };

  if (frame.completedAt - statsShownAt < STATS_INTERVAL_MS) {
    return;
  }
  statsShownAt = frame.completedAt;
  const average = averageTimes();
  status.textContent =
    `${frame.detections.length} person(s) in ${source.name} ` +
    `(${BACKEND_NAMES[detector.executionProvider]}, ` +
    `confidence threshold ${CONFIDENCE_THRESHOLD})`;
  showStats([
    ["Detection", `${completedAt.length} fps`],
    ["Frame grab", ms(average.grabMs)],
    ["Preprocess", ms(average.preprocessMs)],
    ["Inference", ms(average.inferenceMs)],
    ["Postprocess", ms(average.postprocessMs)],
    // From the frame grab to the drawn boxes: the stages above plus drawing.
    ["Latency", ms(average.latencyMs), "total"],
  ]);
}

function averageTimes() {
  const keys = ["grabMs", "preprocessMs", "inferenceMs", "postprocessMs", "latencyMs"];
  const average = {};
  for (const key of keys) {
    average[key] = frameTimes.reduce((sum, times) => sum + times[key], 0) /
      Math.max(1, frameTimes.length);
  }
  return average;
}

// Counts frames the browser has decoded; it changes only when a new video
// frame arrives, unlike currentTime, which advances between frames.
function currentFrameId() {
  const quality = video.getVideoPlaybackQuality?.();
  return quality ? quality.totalVideoFrames : video.currentTime;
}

function newFrameAvailable() {
  const playing = source && (source.kind === "video" || source.kind === "webcam");
  const ready = playing && detector && !video.paused &&
    video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
  return ready && (source.kind === "webcam" || currentFrameId() !== lastFrameId);
}

// Runs as a loop of its own, not tied to display refreshes. The video keeps
// playing at its own frame rate while a frame is detected; the boxes of the
// latest result stay on screen until the next result replaces them. When the
// detector is slower than the video, the newest frame is taken and frames in
// between are not detected.
async function detectionLoop() {
  for (;;) {
    if (!newFrameAvailable()) {
      busy = false;
      await new Promise((resolve) => setTimeout(resolve, IDLE_WAIT_MS));
      continue;
    }
    busy = true;
    lastFrameId = currentFrameId();
    const frameGeneration = generation;
    try {
      const width = video.videoWidth;
      const height = video.videoHeight;
      const { result, start, grabMs } = await detectPixels(video, width, height);
      if (frameGeneration === generation) {
        resizeCanvas(canvas, width, height);
        context.clearRect(0, 0, width, height);
        drawDetections(result.detections);
        const done = performance.now();
        recordFrame({
          detections: result.detections,
          times: { grabMs, ...result.times, latencyMs: done - start },
          completedAt: done,
        });
      }
    } catch (error) {
      status.textContent = `Error: ${error.message}`;
      video.pause();
    }
    // Yield once so input events and painting are not starved.
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// Resolves once no frame is being detected.
async function waitUntilIdle() {
  while (busy) {
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
}

// ---------- sources ----------

function stopSource() {
  video.pause();
  if (video.srcObject) {
    for (const track of video.srcObject.getTracks()) {
      track.stop();
    }
    video.srcObject = null;
  }
  video.removeAttribute("src");
  video.load();
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  source = null;
  switchCameraButton.hidden = true;
  generation += 1;
  frameTimes.length = 0;
  completedAt.length = 0;
  lastFrameId = -1;
  context.clearRect(0, 0, canvas.width, canvas.height);
  stats.replaceChildren();
  pauseButton.textContent = "Pause";
}

async function playVideo(url, name) {
  stopSource();
  source = { kind: "video", name };
  setStageMode("video");
  video.src = url;
  status.textContent = `Loading ${name}...`;
  await video.play();
}

async function startWebcam() {
  stopSource();
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This browser cannot open a webcam here (HTTPS is required).");
  }
  status.textContent = "Waiting for webcam permission...";
  // "ideal" falls back to any camera on devices that have only one.
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: facingMode } },
    audio: false,
  });
  const reported = stream.getVideoTracks()[0]?.getSettings().facingMode;
  const name = reported === "environment" ? "the back camera"
    : reported === "user" ? "the front camera" : "the webcam";
  source = { kind: "webcam", name };
  setStageMode("video");
  video.srcObject = stream;
  await video.play();
  // Camera labels and counts are only listed after permission is granted.
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((device) => device.kind === "videoinput").length;
  switchCameraButton.hidden = source?.kind !== "webcam" || cameras < 2;
}

function switchCamera() {
  facingMode = facingMode === "user" ? "environment" : "user";
  return startWebcam();
}

async function showImage(url, name) {
  stopSource();
  await waitUntilIdle(); // the image uses the same detector
  const image = new Image();
  image.src = url;
  await image.decode();
  source = { kind: "image", name, image };
  await detectImage();
}

// ---------- controls ----------

async function loadDetector(backend) {
  const previous = detector;
  detector = null; // the loop pauses until the new detector is ready
  await waitUntilIdle();
  if (previous) {
    await previous.release();
  }
  status.textContent = "Loading the model...";
  detector = await PersonDetector.create(MODEL_URL, backend);
  frameTimes.length = 0;
  completedAt.length = 0;
}

function setControlsDisabled(disabled) {
  for (const control of [sampleSelect, fileInput, webcamButton, switchCameraButton,
    pauseButton, backendSelect]) {
    control.disabled = disabled;
  }
}

// Runs one user action at a time and reports any error on the page.
async function guarded(task) {
  setControlsDisabled(true);
  try {
    await task();
  } catch (error) {
    status.textContent = `Error: ${error.message}`;
  } finally {
    setControlsDisabled(false);
  }
}

sampleSelect.addEventListener("change", () => guarded(() =>
  playVideo(SAMPLE_VIDEO_URL(sampleSelect.value), `${sampleSelect.value}.mp4`)));

fileInput.addEventListener("change", () => guarded(async () => {
  const file = fileInput.files[0];
  if (!file) {
    return;
  }
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("video/")) {
    await playVideo(url, file.name);
    objectUrl = url; // revoked when the source changes
  } else {
    try {
      await showImage(url, file.name);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  fileInput.value = "";
}));

webcamButton.addEventListener("click", () => guarded(startWebcam));
switchCameraButton.addEventListener("click", () => guarded(switchCamera));

pauseButton.addEventListener("click", () => guarded(async () => {
  if (!source || source.kind === "image") {
    return;
  }
  if (video.paused) {
    await video.play();
    pauseButton.textContent = "Pause";
  } else {
    video.pause();
    pauseButton.textContent = "Play";
  }
}));

backendSelect.addEventListener("change", () => guarded(async () => {
  await loadDetector(backendSelect.value);
  if (source?.kind === "image") {
    await detectImage();
  }
}));

guarded(async () => {
  await loadDetector(backendSelect.value);
  await playVideo(SAMPLE_VIDEO_URL(sampleSelect.value), `${sampleSelect.value}.mp4`);
});
detectionLoop();
