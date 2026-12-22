# Person Detection: Python to C++

An end-to-end **person-detection** project using YOLO11n and COCO val2017. The
same person-detection task is evaluated with **Python/PyTorch** on CPU, **C++/ONNX Runtime** on CPU, and **C++/OpenVINO** on an Intel integrated GPU (iGPU).
The OpenVINO detector is then extended to **video**, where each stage of the
frame pipeline is profiled and optimized on the iGPU. The same model also
runs in the browser with ONNX Runtime Web: try the
[live demo](https://johyeongseob.com/person-detection-python-cpp/).

## YOLO11n Runtime Comparison

![YOLO11n person detection comparison](images/comparison.gif)

🟩 Ground truth is shown in green. 🟦 Python, C++, and OpenVINO predictions
are shown in blue at a confidence threshold of **0.25**.

### Benchmark Results

All implementations evaluated the COCO val2017 `person` category over **5,000**
images with an input size of **640**, batch size **1**, confidence threshold **0.001**, NMS IoU threshold **0.70**, and at most **100** detections per image.


<table width="100%">
  <thead>
    <tr>
      <th>Metric</th>
      <th>GT</th>
      <th>Python CPU</th>
      <th>C++ CPU</th>
      <th>OpenVINO iGPU</th>
      <th>&Delta; (OpenVINO/Python)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Person AP@[0.50:0.95]</td>
      <td align="right">-</td>
      <td align="right">0.5292</td>
      <td align="right">0.5338</td>
      <td align="right">0.5338</td>
      <td align="right">+0.0046</td>
    </tr>
    <tr>
      <td>Person BBoxes</td>
      <td align="right">11,004</td>
      <td align="right">9,019</td>
      <td align="right">9,384</td>
      <td align="right">9,383</td>
      <td align="right">+364</td>
    </tr>
    <tr>
      <td>Model latency</td>
      <td align="right">-</td>
      <td align="right">29.50 ms</td>
      <td align="right">23.01 ms</td>
      <td align="right">5.79 ms</td>
      <td align="right">5.10x</td>
    </tr>
    <tr>
      <td>End-to-end throughput</td>
      <td align="right">-</td>
      <td align="right">22.94 img/s</td>
      <td align="right">20.39 img/s</td>
      <td align="right">47.69 img/s</td>
      <td align="right">2.08x</td>
    </tr>
  </tbody>
</table>

## Video Pipeline Benchmark (Intel iGPU)

The OpenVINO C++ detector processes video frames on the Intel Arc B390 iGPU.
The frame pipeline is changed one step at a time, and each step is measured
against the previous one. The last pipeline replaces the C++ detector with
Intel's DL Streamer for comparison.

![YOLO11n person detection on four Intel sample videos](images/video_demo.gif)

The OpenVINO C++ detector on the iGPU, with boxes for the `person` class at a
confidence threshold of **0.25**. Clips from the Intel IoT DevKit
[sample videos](https://github.com/intel-iot-devkit/sample-videos)
(`classroom`, `worker-zone-detection`, `people-detection`, and
`person-bicycle-car-detection`), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); detection boxes were
added, and the clips were trimmed and scaled.

- **Video:** MOT17-04, a single sequence of 1,050 frames at 30 fps (a crowded
  street at night, filmed from a fixed high viewpoint). It is encoded to H.264
  at 1080p, 720p, and 480p with identical settings, so resolution is the only
  difference.
- **Measurement:** throughput is frames divided by wall time, from decoding to
  final detections. Frame latency runs from reading a frame until its
  detections are ready. Values are the mean of **3** runs after 10 warm-up
  frames or iterations, with no output video written. Confidence threshold
  **0.25**, NMS IoU threshold **0.70**, input size **640**.
- **Thermal state:** the laptop lowers its power limit after 20 to 30 seconds
  of heavy load, which cut throughput by up to 25% in back-to-back runs. Each
  setting is therefore measured after 75 seconds idle, so every setting starts
  from the same state. Throughput under continuous load is measured separately
  [below](#sustained-load).
- **Environment:** Intel Core Ultra X7 358H, WSL 2 Ubuntu 24.04, AC power,
  Windows *Best performance* mode, Intel GPU compute runtime 26.40, OpenVINO
  2026.5.0, OpenCV 4.6.0. Pipelines A to C use GStreamer 1.24.2; pipeline D
  uses DL Streamer 2026.3.0 with its bundled GStreamer 1.28.8.

![Video pipeline throughput by resolution](images/video_throughput.png)

- **Sequential inference (A, B):** each frame waits for its inference result
  before the next frame is prepared, so the CPU and the iGPU take turns.
- **Infer requests (C, D):** the number of frames whose inference can be in
  flight at the same time. With 2 or more, the CPU prepares the next frame
  while the iGPU runs inference on the current one.
- **THROUGHPUT hint (solid lines):** an OpenVINO setting that favors frames per
  second over the delay of each frame. It splits the iGPU into 2 streams, so
  two inferences run at the same time. The default LATENCY hint (dotted lines)
  uses one stream.

The chart is created from the result files with
[`evaluation/create_video_throughput_chart.py`](evaluation/create_video_throughput_chart.py).

Throughput (frames per second):

| Pipeline | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| A. OpenCV `VideoCapture` (FFmpeg), sequential inference | 291.5 | 264.1 | 211.9 |
| B. GStreamer `queue` + `appsink`, sequential inference | 303.9 | 295.3 | 275.9 |
| C. B + asynchronous inference, 2 infer requests | 436.5 | 432.4 | 392.4 |
| C. B + asynchronous inference, THROUGHPUT hint, 4 infer requests | **660.8** | **647.8** | **501.6** |
| D. DL Streamer `gvadetect`, default settings | 420.1 | 399.8 | 365.1 |
| D. DL Streamer `gvadetect`, THROUGHPUT hint | 491.8 | 465.5 | 418.5 |
| Best (C) vs A | 2.27x | 2.45x | 2.37x |

Each step of pipelines A to C against the previous one:

| Step | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| GStreamer decoding (A to B) | +4% | +12% | +30% |
| Asynchronous inference, 2 requests (B to C) | +44% | +46% | +42% |
| THROUGHPUT hint, 4 requests | +51% | +50% | +28% |

### GStreamer Decoding

Per-frame stage times at 1080p (mean):

| Pipeline | Decode | Preprocess | Inference | Postprocess | Frame | CPU cores used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. OpenCV | 0.89 ms | 0.66 ms | 2.74 ms | 0.43 ms | 4.72 ms | 5.1 of 16 |
| B. GStreamer | 0.04 ms | 0.69 ms | 2.44 ms | 0.44 ms | 3.62 ms | 6.5 of 16 |

In pipeline B, decoding runs ahead in GStreamer threads behind the `queue`, so
*Decode* is only the time spent waiting for the next frame. The gain grows with
resolution because decoding cost grows with it: at 1080p, about 1.1 ms of
decoding moves off the critical path, at the cost of more CPU time. Inference
is now about two thirds of each frame.

### Asynchronous Inference

In pipelines A and B, `infer()` blocks: the CPU waits while the iGPU runs
inference, and the iGPU waits while the CPU decodes, preprocesses, and
postprocesses. Pipeline C keeps several infer requests in flight with
`start_async()`. While the iGPU runs inference on one frame, the CPU prepares
the next frame and postprocesses the previous one. Results are collected in
frame order, and each infer request owns its own reused buffers. Detection
counts are identical to sequential inference.

- **Two infer requests** remove the idle time on both sides: +42% to +46% over
  pipeline B.
- **OpenVINO's THROUGHPUT hint** additionally splits the iGPU into 2 streams
  that run two inferences at the same time, and recommends 4 infer requests.
  This adds about 50% at 480p and 720p.
- **At 1080p** the hint adds 28%. The CPU now uses 12 of 16 cores, and
  decoding is the CPU work that grows with resolution, so the bottleneck moves
  from the iGPU to CPU decoding.

Infer requests and frame latency (1080p):

| Pipeline | Throughput | Frame latency (mean) | Frame latency (p95) | CPU cores used |
| --- | ---: | ---: | ---: | ---: |
| A. Sequential, OpenCV | 211.9 fps | 4.72 ms | 5.66 ms | 5.1 |
| B. Sequential, GStreamer | 275.9 fps | 3.62 ms | 4.42 ms | 6.5 |
| C. 2 requests | 392.4 fps | 6.88 ms | 8.11 ms | 9.9 |
| C. 4 requests | 392.8 fps | 11.90 ms | 13.55 ms | 9.8 |
| C. THROUGHPUT hint, 2 requests | 436.6 fps | 6.06 ms | 7.96 ms | 10.8 |
| C. THROUGHPUT hint, 4 requests | **501.6 fps** | 9.05 ms | 12.89 ms | 12.0 |
| C. THROUGHPUT hint, 8 requests | 515.5 fps | 16.35 ms | 21.11 ms | 12.2 |

With a single iGPU stream (the default LATENCY hint), more than 2 requests only
add queueing: 4 requests give the same throughput as 2 at almost twice the
latency. With 2 streams, 4 requests keep both streams busy. 8 requests add 3%,
which is within the run-to-run spread, at almost twice the latency. The
THROUGHPUT hint with 2 requests has the lowest latency of the asynchronous
settings, and with 4 requests the best balance of throughput and latency.
Every setting stays well within the 33 ms frame interval of a 30 fps camera.

### DL Streamer (Pipeline D)

[DL Streamer](https://github.com/open-edge-platform/dlstreamer) is Intel's
GStreamer framework for video analytics. Its `gvadetect` element does
preprocessing, OpenVINO inference, and YOLO11 post-processing in one element.
Pipeline D keeps the decoder front end of pipelines B and C and replaces the
C++ detector with `gvadetect`, using the same OpenVINO IR. Its default settings
match pipeline C with 2 requests: the LATENCY hint with 2 infer requests.

| Resolution | C, 2 requests | D, default | C, THROUGHPUT | D, THROUGHPUT |
| --- | ---: | ---: | ---: | ---: |
| 480p | 436.5 fps | 420.1 fps | **660.8 fps** | 491.8 fps |
| 720p | 432.4 fps | 399.8 fps | **647.8 fps** | 465.5 fps |
| 1080p | 392.4 fps | 365.1 fps | **501.6 fps** | 418.5 fps |
| C vs D | +4% to +8% | | +20% to +39% | |

- With the default settings, the hand-written pipeline is 4% to 8% faster.
  With the THROUGHPUT hint, it is 20% to 39% faster. `gvadetect` reached its
  best throughput while using fewer CPU cores (7.7 to 11.0, against 11.3 to
  12.0 for pipeline C), so the gap is not explained by CPU time alone. Its
  internal stages were not profiled.
- The two pipelines prepare the input differently. `gvadetect` takes the
  decoder's I420 frames directly and preprocesses them with OpenCV on the CPU,
  while pipeline C converts frames to BGR first. Person detections differ by
  at most 1% (17,614 / 17,798 / 17,574 against 17,634 / 17,622 / 17,481).
- `gvadetect` has no option to keep only one class, so it post-processes all
  80 COCO classes, and only `person` detections are counted. Detections are
  counted in a separate, untimed run.
- In a quick check, `pre-process-backend=ie`, which moves resizing into the
  OpenVINO model, changed throughput by less than 5%. Hardware video decoding
  (VA-API) is not available in this WSL 2 setup, so decoding stays on the CPU in every pipeline.

### Sustained Load

Each setting above runs for about 10 seconds after an idle period. For
continuous video, the 1080p THROUGHPUT settings were also run 60 times in a
row (about 3 minutes):

| 1080p, THROUGHPUT hint | First 3 runs | Last 20 runs | Change |
| --- | ---: | ---: | ---: |
| C, 4 requests | 513.9 fps | 397.9 fps | -23% |
| D, DL Streamer | 421.1 fps | 320.8 fps | -24% |

Throughput drops after 20 to 30 seconds, when the laptop lowers its power
limit, and then stays roughly level. Pipeline C stays 24% ahead of pipeline D under
continuous load.

### RTSP Camera Input

The results above read a file as fast as possible. A camera instead sends 30
frames per second, so the question becomes whether a pipeline keeps up, and how
long each frame waits for its detections. To test this without a camera, the
recorded 1080p MOT17-04 video is streamed over RTSP in real time:
[MediaMTX](https://github.com/bluenviron/mediamtx) v1.23.0 serves the stream,
and ffmpeg loops the file into it at 30 fps, sending the H.264 data unchanged
([`scripts/stream_rtsp.sh`](scripts/stream_rtsp.sh)). Server and pipeline run
on the same laptop. The pipelines read the stream with `rtspsrc` over TCP;
only the file reader is replaced, and decoding and everything after it are
unchanged.

- **Frames:** each run processes 1,050 frames, one full loop of the video.
  Person detections are identical to the file input (17,481 for B and C, 17,574
  for D), so every frame arrives and is decoded completely.
- **Missed frames:** counted from gaps in the frame timestamps.
- **Latency:** from a frame's arrival at the receiver until its detections are
  ready. `rtspsrc` timestamps each frame from the time its data arrived. Encoding
  and sending on the camera side are not included.
- **Runs:** mean of 3 runs after 75 seconds idle, timed from the first frame,
  so connecting and waiting for the first keyframe are excluded. One stream
  (one camera) was measured; several streams at once were not.

| 1080p, one RTSP stream | Frames per second | Missed frames | Latency (mean) | Latency (p95) | Latency (max) | CPU cores used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B. Sequential inference | 30.02 | 0 | 45.7 ms | 50.1 ms | 58.5 ms | 0.6 |
| C. THROUGHPUT hint, 4 requests, before the change below | 30.03 | 0 | 175.0 ms | 179.5 ms | 185.6 ms | 0.6 |
| C. THROUGHPUT hint, 4 requests | 30.03 | 0 | **46.1 ms** | 50.4 ms | 78.4 ms | 0.5 |
| D. DL Streamer, default settings | 30.00 | 0 | 45.5 ms | 50.1 ms | 62.5 ms | 0.6 |
| D. DL Streamer, THROUGHPUT hint | 30.00 | 0 | 45.4 ms | 49.7 ms | 57.4 ms | 0.6 |

- **All pipelines keep up** with one 30 fps camera, with no missed frames and a
  latency of about 46 ms. Preprocessing, inference and postprocessing take
  4 to 5 ms of it. The rest is the time before a frame reaches the detector:
  depayloading, decoding, and the queue behind the decoder.
- **Collecting results as soon as they finish:** pipeline C first collected a
  result only when all 4 infer requests were in use. With a file, frames are
  always ready, so this costs nothing. With a camera, a new frame comes only
  every 33 ms, so each result waited for 3 more frames to arrive, and latency
  rose to 175 ms. Pipeline C now checks for finished requests while it waits
  for the next frame, which brought latency down to 46 ms (3.8x lower) with
  the same 4 requests. File-input throughput did not change.
- **DL Streamer start-up:** `gvadetect` compiles the model when the pipeline
  starts. A file simply waits, but a camera keeps sending, so the frames that
  arrive in the first 1.2 seconds queue up, and the first frames waited up to
  1.25 seconds for their detections. The D results skip the first 3 seconds
  of each run; the C++ pipelines compile the model before connecting.
- **Not measured:** how many cameras one iGPU can serve at once. One stream
  uses about 6% of pipeline C's 1080p file throughput (501.6 fps), so about 16
  streams is only a theoretical upper bound; per-stream decoding on the CPU
  would likely lower it.

The pre-change result is kept in
[`results/yolo11n/video/before_early_collection/`](results/yolo11n/video/before_early_collection/).
Commands are in [`cpp/openvino/README.md`](cpp/openvino/README.md#rtsp-input).

### OpenVINO Version

The video results were measured with OpenVINO 2026.5.0, the version DL
Streamer 2026.3.0 uses. Pipelines B and C were also measured with OpenVINO
2026.2.1 in the same way ([results](results/yolo11n/video/openvino_2026.2/)).
Detections were identical, and throughput differed by at most 2%, except +6%
for pipeline C at 720p.

### Buffer Reuse

The first video measurements showed preprocessing taking longer than
inference, and throughput changing from run to run. Counting page faults showed
why: the detector allocated new letterbox, blob, and input-tensor buffers for
every frame, and glibc returned these multi-megabyte buffers to the operating
system after each frame, causing about 1,800 page faults per frame.

The detector now allocates these buffers once. It letterboxes into a reused
canvas and writes the normalized RGB planes directly into the input tensor
owned by the OpenVINO infer request, so no intermediate blob or copy is needed.
Detections are unchanged: the old and new detectors produced identical boxes
and scores on both CPU and iGPU.

| Pipeline A, 480p, iGPU | Before | After |
| --- | ---: | ---: |
| Page faults per run (1,050 frames) | 1,933,586 | 60,539 |
| Preprocess | 4.15 ms | 0.63 ms |
| Inference | 3.19 ms | 2.48 ms |
| Frame time | 8.20 ms | 3.76 ms |
| Throughput | 122.0 fps | **266.7 fps (2.2x)** |

Page faults were counted with `/usr/bin/time` over one run. The video results
are stored in [`results/yolo11n/video/`](results/yolo11n/video/), and the
measurements taken before this change are kept in
[`results/yolo11n/video/before_buffer_reuse/`](results/yolo11n/video/before_buffer_reuse/).
The before/after numbers and the COCO image results above were measured with
OpenVINO 2026.2.1, before the final video measurement, and are kept as
originally reported. Commands to prepare the videos and run the benchmark are
in [`cpp/openvino/README.md`](cpp/openvino/README.md#video-benchmark).

## Browser Demo

**Live demo:** <https://johyeongseob.com/person-detection-python-cpp/>

The same YOLO11n model also runs in the browser with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) 1.31.1: on the
visitor's GPU through WebGPU, or on the CPU through WebAssembly (WASM) when
WebGPU is not available. Videos, images, and the webcam stream stay on the
device and are not uploaded.

- **Processing:** preprocessing and post-processing are rewritten in
  JavaScript after the C++ detector: letterbox resize with gray (114) padding,
  the `person` class only, confidence threshold **0.25**, and NMS IoU
  threshold **0.70**.
- **Inputs:** the four Intel sample videos, a local video or image file, or a
  webcam.
- **Display:** the video plays at its own frame rate, and the boxes of the
  latest detection are drawn over it until the next detection replaces them.
  When detection is slower than the video, the frames in between are not
  detected.

### Check Against the C++ Detector

The browser detector was compared with the C++ ONNX Runtime detector on the
first 50 COCO val2017 images in file-name order. A box matches when its IoU
with a C++ box is at least 0.5; an image passes when every box matches with
score differences up to 0.001 and coordinate differences up to 0.5 px.

| Backend | Images passed | Person boxes (C++ / browser / matched) | Max score difference | Max box difference |
| --- | ---: | ---: | ---: | ---: |
| WebGPU | 44 / 50 | 139 / 139 / 139 | 0.012 | 1.6 px |
| WASM | 44 / 50 | 139 / 139 / 139 | 0.012 | 1.6 px |

Both backends differ on the same 6 images, so the differences come from the
input rather than the backend. On 2 images, the browser applies the JPEG color
profile and decodes different pixels. On the other 4, the decoded pixels are
identical, so the difference arises in the 640 x 640 resize; OpenCV computes
the bilinear resize in fixed-point arithmetic and the demo in floating point.

### Reference Speed

Measured on the development laptop (Intel Core Ultra X7 358H, Intel Arc B390
iGPU, Chromium-based browser). Browser speed depends on the device and
browser, and it is not comparable with the native video benchmark above,
which uses a different engine and controlled measurement conditions.

One 1080p MOT17-04 frame, median of 20 runs:

| Backend | Preprocess | Inference | Postprocess |
| --- | ---: | ---: | ---: |
| WebGPU | 2.8 ms | 13.4 ms | 0.6 ms |
| WASM (1 thread) | 2.7 ms | 183.1 ms | 0.5 ms |

Sample videos with WebGPU (detections per second and latency from copying a
frame to drawing its boxes, averaged over 30 frames):

| Video | Video frame rate | Detections per second | Latency |
| --- | ---: | ---: | ---: |
| `classroom` (1080p) | 30 | 29 | 32 ms |
| `worker-zone-detection` (1080p) | 60 | 35 | 29 ms |
| `people-detection` (768 x 432) | 12 | 12 | 24 ms |

With WASM, `people-detection` was detected about 6 times per second with
about 190 ms latency. GitHub Pages cannot send the cross-origin isolation
headers that multithreaded WASM requires, so WASM runs on one thread.

Overlapping the next frame's copy and preprocessing with the current
inference, as in pipeline C, was tried and reverted: in the browser both the
frame read-back from the video and WebGPU inference use the GPU. Inference
rose from about 15 ms to 24 ms, and the 1080p `classroom` video was detected
only about 10 times per second.

### Run Locally

Copy the model and the sample videos into `browser-demo/assets/`, then serve
the folder:

```bash
bash scripts/prepare_browser_demo.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory browser-demo
```

Open <http://127.0.0.1:8000/>. WebGPU and the webcam need a secure context,
which `localhost` and `127.0.0.1` provide.

To repeat the check against the C++ detector, build the C++ programs
([`cpp/README.md`](cpp/README.md)), put COCO val2017 images in
`datasets/coco/val2017/`, record the C++ detections, and serve the repository
root:

```bash
python3 evaluation/create_browser_demo_reference.py
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8000/browser-demo/compare.html> and run the check.

The [`Browser Demo`](.github/workflows/browser-demo.yml) workflow builds the
site with `scripts/prepare_browser_demo.sh --site` on each push to `main`
and publishes it to GitHub Pages.

## Repository Layout

```text
.
|-- configs/                 Shared experiment settings
|-- python/                  Python programs, dependencies, and documentation
|-- cpp/                     C++17, CMake, and C++ documentation
|-- docker/                  Reproducible container definitions
|-- web/                     Browser interface for the C++ HTTP server
|-- browser-demo/            In-browser demo with ONNX Runtime Web
|-- evaluation/              Shared COCO evaluation and comparison tools
|-- datasets/                Downloaded data and dataset utilities
|-- models/                  Models shared by Python and C++
|-- outputs/                 Generated images and raw predictions
|-- results/                 Compact evaluation summaries tracked by Git
|-- .gitignore
`-- README.md
```

Datasets, model weights, and generated outputs are excluded from Git. Python
and C++ share the same `configs/`, `datasets/`, `models/`, and `outputs/`
directories to support fair comparisons.

## Common Data and Model Setup

The Python and ONNX Runtime CPU pipelines use WSL 2 with Ubuntu 22.04. The
OpenVINO iGPU pipeline uses Ubuntu 24.04 for Intel Arc B390 compute-runtime
support. Clone the repository and enter it from WSL:

```bash
git clone https://github.com/johyeongseob/person-detection-python-cpp.git
cd person-detection-python-cpp
```

For a repository stored on the Windows filesystem:

```bash
cd /mnt/c/Users/YOUR_WINDOWS_USERNAME/PATH_TO_PROJECT
```

Download COCO val2017 images and annotations:

```bash
sudo apt update
sudo apt install -y wget unzip
mkdir -p datasets/coco
wget -c -P datasets/coco \
  https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip
wget -c -P datasets/coco \
  https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q datasets/coco/val2017.zip -d datasets/coco
unzip -q datasets/coco/annotations_trainval2017.zip -d datasets/coco
```

### Download YOLO11n

YOLO11n is a common project asset shared by Python and C++. Model files are
ignored by Git. After installing the Python dependencies described in
[`python/README.md`](python/README.md), download the official Ultralytics
weights from the repository root:

```bash
mkdir -p models/yolo11n
(
  cd models/yolo11n
  python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
)
ls -lh models/yolo11n/yolo11n.pt
```

The shared model locations are:

```text
models/yolo11n/yolo11n.pt      Python model
models/yolo11n/yolo11n.onnx    ONNX Runtime C++ model
models/yolo11n/openvino/       OpenVINO IR model and metadata
```

## Configuration

All runtimes share one configuration file. Backend-specific model paths and
devices are stored alongside the common dataset and evaluation settings.

```text
configs/yolo11n/person_detection.yaml
```

The shared keys define the model and dataset paths, input size, detection and
evaluation thresholds, maximum detections, and output directories.


## Docker

<p align="center">
  <img src="images/detection_http.png" alt="C++ person-detection HTTP server running in Docker" width="650">
</p>

The public Docker image packages the C++ CPU applications, HTTP server,
OpenCV runtime, and ONNX Runtime in an Ubuntu 22.04 environment. Model files,
datasets, and generated outputs remain outside the image and are mounted at
runtime.

Pull the prebuilt image from Docker Hub:

```bash
docker pull johyeongseob/person-detection-cpp:dev
```

Prepare the external YOLO11n ONNX model with the provided script. On its first
run, the script creates `.venv`, installs the pinned Python dependencies,
downloads the official PyTorch weights, and exports them to ONNX:

```bash
bash scripts/prepare_yolo11n.sh
```


Start the C++ person-detection web server from Linux or WSL:

```bash
docker run --rm \
  --publish 8080:8080 \
  --volume "$(pwd)/models:/workspace/models:ro" \
  johyeongseob/person-detection-cpp:dev
```

To stop the server from another terminal, find the running container and stop
it with its container ID:

```bash
docker ps
docker stop <CONTAINER_ID>
```

The `--rm` option removes the container automatically after it stops.

Open the browser interface and upload an image:

```text
http://localhost:8080
```

The model is loaded once when the server starts. Each `POST /detect` request
runs the existing C++ detector and returns a JPEG with person bounding boxes.
`GET /health` provides a lightweight status check.

Available routes:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Browser image-upload interface |
| `POST` | `/detect` | Run person detection and return an annotated JPEG |
| `GET` | `/health` | Return server status as JSON |

The container isolates the application dependencies, so users do not need to
install OpenCV, ONNX Runtime, or CMake on the host. Docker itself and the
external model file are still required.

## Citation

This project uses Ultralytics YOLO11, the Microsoft COCO dataset, and the
MOT17 benchmark. MOT17 is distributed under the
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) license;
only MOT17-04 is used, for non-commercial benchmarking. The video demo uses the
Intel IoT DevKit [sample videos](https://github.com/intel-iot-devkit/sample-videos),
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bibtex
@software{yolo11_ultralytics,
  author = {Glenn Jocher and Jing Qiu},
  title = {Ultralytics YOLO11},
  version = {11.0.0},
  year = {2024},
  url = {https://github.com/ultralytics/ultralytics},
  orcid = {0000-0001-5950-6979, 0000-0003-3783-7069},
  license = {AGPL-3.0}
}

@inproceedings{lin2014microsoft,
  title = {Microsoft COCO: Common Objects in Context},
  author = {Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and
            Hays, James and Perona, Pietro and Ramanan, Deva and
            Doll{\'a}r, Piotr and Zitnick, C. Lawrence},
  booktitle = {European Conference on Computer Vision},
  pages = {740--755},
  year = {2014},
  organization = {Springer}
}

@article{milan2016mot16,
  title = {{MOT16}: A Benchmark for Multi-Object Tracking},
  author = {Milan, Anton and Leal-Taix{\'e}, Laura and Reid, Ian and
            Roth, Stefan and Schindler, Konrad},
  journal = {arXiv preprint arXiv:1603.00831},
  year = {2016}
}
```
