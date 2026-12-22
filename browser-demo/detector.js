// YOLO11n person detection with ONNX Runtime Web.
//
// Preprocessing and post-processing follow the C++ detector
// (cpp/src/person_detector.cpp): letterbox with gray (114) padding, RGB
// planes scaled to 0-1, person-only decoding, and OpenCV-style NMS.

export const INPUT_SIZE = 640;
export const CONFIDENCE_THRESHOLD = 0.25;
export const NMS_IOU_THRESHOLD = 0.7;
export const MAX_DETECTIONS = 100;

const CLASS_COUNT = 80;
const BOX_VALUES = 4;
const PERSON_CLASS = 0;
const PAD_VALUE = 114;

export const BACKENDS = ["webgpu", "wasm"];

export class PersonDetector {
  // backend: "auto" tries WebGPU first and falls back to WASM.
  static async create(modelUrl, backend = "auto") {
    const candidates = backend === "auto" ? BACKENDS : [backend];
    const model = await fetchModel(modelUrl);
    let lastError = null;
    for (const executionProvider of candidates) {
      try {
        if (executionProvider === "webgpu" && !(await webGpuAvailable())) {
          throw new Error("WebGPU is not available in this browser.");
        }
        const session = await ort.InferenceSession.create(model, {
          executionProviders: [executionProvider],
          graphOptimizationLevel: "all",
        });
        const detector = new PersonDetector(session, executionProvider);
        await detector.warmUp();
        return detector;
      } catch (error) {
        lastError = error;
      }
    }
    throw lastError;
  }

  constructor(session, executionProvider) {
    this.session = session;
    this.executionProvider = executionProvider;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
    // Reused for every frame, like the C++ detector's buffers.
    this.input = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  }

  // The first run compiles GPU shaders and allocates buffers, so run once on
  // a blank frame before any timed detection.
  async warmUp() {
    this.input.fill(PAD_VALUE / 255);
    const tensor = new ort.Tensor("float32", this.input, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    await this.session.run({ [this.inputName]: tensor });
  }

  async release() {
    await this.session.release();
  }

  // Preprocess RGBA ImageData into the input buffer. Detections run one at a
  // time, so the single buffer is never in use by two frames.
  prepare(pixels) {
    const start = performance.now();
    const geometry = letterbox(pixels, INPUT_SIZE, this.input);
    return {
      tensor: new ort.Tensor("float32", this.input, [1, 3, INPUT_SIZE, INPUT_SIZE]),
      geometry,
      width: pixels.width,
      height: pixels.height,
      preprocessMs: performance.now() - start,
    };
  }

  // Run the model on a prepared input and decode person boxes.
  async infer(prepared) {
    const start = performance.now();
    const outputs = await this.session.run({ [this.inputName]: prepared.tensor });
    const inferred = performance.now();

    const output = outputs[this.outputName];
    const detections = decode(
      output.data, output.dims, prepared.geometry, prepared.width, prepared.height);
    const done = performance.now();
    return {
      detections,
      times: {
        preprocessMs: prepared.preprocessMs,
        inferenceMs: inferred - start,
        postprocessMs: done - inferred,
      },
    };
  }

  // pixels: RGBA ImageData of the original image.
  async detect(pixels) {
    return this.infer(this.prepare(pixels));
  }
}

async function webGpuAvailable() {
  if (!navigator.gpu) {
    return false;
  }
  return (await navigator.gpu.requestAdapter()) !== null;
}

// Download the model once so a backend fallback does not fetch it again.
async function fetchModel(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Could not load the model (${response.status}).`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

// Letterbox into a planar RGB float tensor. Mirrors cv::resize(INTER_LINEAR)
// with half-pixel centers and cv::copyMakeBorder with value 114.
export function letterbox(pixels, size, out) {
  const { width, height, data } = pixels;
  const scale = Math.fround(Math.min(size / width, size / height));
  const resizedWidth = Math.round(Math.fround(width * scale));
  const resizedHeight = Math.round(Math.fround(height * scale));
  const horizontal = Math.fround((size - resizedWidth) / 2);
  const vertical = Math.fround((size - resizedHeight) / 2);
  const left = Math.round(horizontal - 0.1);
  const top = Math.round(vertical - 0.1);

  const plane = size * size;
  out.fill(PAD_VALUE / 255);

  const xs = sampleCoordinates(resizedWidth, width);
  const ys = sampleCoordinates(resizedHeight, height);
  for (let y = 0; y < resizedHeight; y += 1) {
    const y0 = ys.index[y];
    const y1 = Math.min(y0 + 1, height - 1);
    const wy = ys.weight[y];
    const row0 = y0 * width * 4;
    const row1 = y1 * width * 4;
    const target = (top + y) * size + left;
    for (let x = 0; x < resizedWidth; x += 1) {
      const x0 = xs.index[x];
      const x1 = Math.min(x0 + 1, width - 1);
      const wx = xs.weight[x];
      for (let channel = 0; channel < 3; channel += 1) {
        const a = data[row0 + x0 * 4 + channel];
        const b = data[row0 + x1 * 4 + channel];
        const c = data[row1 + x0 * 4 + channel];
        const d = data[row1 + x1 * 4 + channel];
        const top_ = a + (b - a) * wx;
        const bottom = c + (d - c) * wx;
        const value = Math.round(top_ + (bottom - top_) * wy);
        out[channel * plane + target + x] = value / 255;
      }
    }
  }
  return { scale, left, top };
}

function sampleCoordinates(destination, source) {
  const index = new Int32Array(destination);
  const weight = new Float32Array(destination);
  const ratio = source / destination;
  for (let i = 0; i < destination; i += 1) {
    let position = (i + 0.5) * ratio - 0.5;
    let base = Math.floor(position);
    let fraction = position - base;
    if (base < 0) {
      base = 0;
      fraction = 0;
    }
    if (base >= source - 1) {
      base = source - 1;
      fraction = 0;
    }
    index[i] = base;
    weight[i] = fraction;
  }
  return { index, weight };
}

// Decode the [1, 84, N] output: keep candidates whose best class is person.
export function decode(output, dims, geometry, imageWidth, imageHeight) {
  const count = dims[2];
  if (dims.length !== 3 || dims[1] !== BOX_VALUES + CLASS_COUNT) {
    throw new Error(`Unexpected YOLO11 output shape: [${dims}]`);
  }
  const boxes = [];
  for (let i = 0; i < count; i += 1) {
    let best = PERSON_CLASS;
    let confidence = output[BOX_VALUES * count + i];
    for (let classId = 1; classId < CLASS_COUNT; classId += 1) {
      const score = output[(BOX_VALUES + classId) * count + i];
      if (score > confidence) {
        confidence = score;
        best = classId;
      }
    }
    if (best !== PERSON_CLASS || confidence < CONFIDENCE_THRESHOLD) {
      continue;
    }
    const box = restoreBox(
      output[i], output[count + i], output[2 * count + i], output[3 * count + i],
      geometry, imageWidth, imageHeight);
    if (box.width * box.height <= 0) {
      continue;
    }
    boxes.push({ ...box, confidence });
  }
  return nms(boxes, CONFIDENCE_THRESHOLD, NMS_IOU_THRESHOLD, MAX_DETECTIONS);
}

function restoreBox(centerX, centerY, width, height, geometry, imageWidth, imageHeight) {
  const { scale, left: padLeft, top: padTop } = geometry;
  const clamp = (value, max) => Math.min(Math.max(value, 0), max);
  const left = clamp((centerX - width / 2 - padLeft) / scale, imageWidth);
  const top = clamp((centerY - height / 2 - padTop) / scale, imageHeight);
  const right = clamp((centerX + width / 2 - padLeft) / scale, imageWidth);
  const bottom = clamp((centerY + height / 2 - padTop) / scale, imageHeight);
  return {
    x: left,
    y: top,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}

// Same rules as cv::dnn::NMSBoxes with eta 1 and no top-k: scores above the
// threshold, stable descending order, and a box is kept when its IoU with
// every kept box is at most the NMS threshold.
export function nms(boxes, scoreThreshold, iouThreshold, maxDetections) {
  const order = boxes
    .map((box, index) => ({ box, index }))
    .filter(({ box }) => box.confidence > scoreThreshold)
    .sort((a, b) => b.box.confidence - a.box.confidence || a.index - b.index);
  const kept = [];
  for (const { box } of order) {
    if (kept.every((other) => iou(box, other) <= iouThreshold)) {
      kept.push(box);
      if (kept.length === maxDetections) {
        break;
      }
    }
  }
  return kept;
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
