# Person Detection: Python to C++

An end-to-end **person-detection** project using YOLO11n and COCO val2017. The
same person-detection task is evaluated with **Python/PyTorch** on CPU, **C++/ONNX Runtime** on CPU, and **C++/OpenVINO** on an Intel integrated GPU (iGPU).
The OpenVINO detector is then extended to **video**, where each stage of the
frame pipeline is profiled and optimized on the iGPU.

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
against the previous one.

- **Video:** MOT17-04, a single sequence of 1,050 frames at 30 fps (a crowded
  street at night, filmed from a fixed high viewpoint). It is encoded to H.264
  at 1080p, 720p, and 480p with identical settings, so resolution is the only
  difference.
- **Measurement:** throughput is frames divided by wall time, from decoding to
  final detections. Frame latency runs from reading a frame until its
  detections are ready. Values are the mean of **3** runs after 10 warm-up
  iterations, with no output video written. Confidence threshold **0.25**, NMS
  IoU threshold **0.70**, input size **640**.
- **Environment:** Intel Core Ultra X7 358H, WSL 2 Ubuntu 24.04, OpenVINO
  2026.2.1, GStreamer 1.24.2, OpenCV 4.6.0.

Throughput (frames per second):

| Pipeline | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| A. OpenCV `VideoCapture` (FFmpeg), sequential inference | 266.7 | 246.2 | 205.1 |
| B. GStreamer `queue` + `appsink`, sequential inference | 273.8 | 280.5 | 259.5 |
| C. B + asynchronous inference, 2 infer requests | 416.1 | 402.0 | 366.2 |
| C. B + asynchronous inference, THROUGHPUT hint, 4 infer requests | **546.9** | **521.0** | **391.8** |
| Best vs A | 2.05x | 2.12x | 1.91x |

Each step against the previous one:

| Step | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| GStreamer decoding (A to B) | +3% | +14% | +27% |
| Asynchronous inference, 2 requests (B to C) | +52% | +43% | +41% |
| THROUGHPUT hint, 4 requests | +31% | +30% | +7% |

Pipeline A was measured in an earlier session; B and C were measured together.

### GStreamer Decoding

Per-frame stage times at 1080p (mean):

| Pipeline | Decode | Preprocess | Inference | Postprocess | Frame | CPU cores used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. OpenCV | 0.94 ms | 0.67 ms | 2.84 ms | 0.43 ms | 4.88 ms | 5.2 of 16 |
| B. GStreamer | 0.05 ms | 0.72 ms | 2.64 ms | 0.45 ms | 3.86 ms | 6.2 of 16 |

In pipeline B, decoding runs ahead in GStreamer threads behind the `queue`, so
*Decode* is only the time spent waiting for the next frame. The gain grows with
resolution because decoding cost grows with it: at 1080p, about 0.9 ms of
decoding moves off the critical path, at the cost of more CPU time. Inference
is now about 70% of each frame.

### Asynchronous Inference

In pipelines A and B, `infer()` blocks: the CPU waits while the iGPU runs
inference, and the iGPU waits while the CPU decodes, preprocesses, and
postprocesses. Pipeline C keeps several infer requests in flight with
`start_async()`. While the iGPU runs inference on one frame, the CPU prepares
the next frame and postprocesses the previous one. Results are collected in
frame order, and each infer request owns its own reused buffers. Detection
counts are identical to sequential inference.

- **Two infer requests** remove the idle time on both sides: +41% to +52% over
  pipeline B.
- **OpenVINO's THROUGHPUT hint** additionally splits the iGPU into 2 streams
  that run two inferences at the same time, and recommends 4 infer requests.
  This adds 30% at 480p and 720p, more than one inference at a time can
  deliver.
- **At 1080p** the hint adds only 7%. The CPU now uses 11 of 16 cores to
  decode and convert 1080p frames and cannot supply frames any faster, so the
  bottleneck has moved from the iGPU to CPU decoding.

Higher throughput comes with higher frame latency (1080p):

| Pipeline | Throughput | Frame latency (mean) | Frame latency (p95) | CPU cores used |
| --- | ---: | ---: | ---: | ---: |
| A. Sequential, OpenCV | 205.1 fps | 4.88 ms | 5.80 ms | 5.2 |
| B. Sequential, GStreamer | 259.5 fps | 3.86 ms | 4.68 ms | 6.2 |
| C. 2 requests | 366.2 fps | 7.43 ms | 8.95 ms | 9.6 |
| C. 4 requests | 332.7 fps | 14.10 ms | 15.98 ms | 9.4 |
| C. THROUGHPUT hint, 4 requests | **391.8 fps** | 11.74 ms | 13.78 ms | 11.4 |
| C. THROUGHPUT hint, 8 requests | 376.6 fps | 22.59 ms | 27.44 ms | 11.1 |

With a single iGPU stream, more than 2 requests only add queueing: 4 requests
are slower than 2 and double the latency. Two requests are the best choice
when latency matters, and the THROUGHPUT hint with 4 requests when throughput
matters. Every setting stays well within the 33 ms frame interval of a 30 fps
camera.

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
The COCO image results above were measured before this change and are kept as
originally reported. Commands to prepare the videos and run the benchmark are
in [`cpp/openvino/README.md`](cpp/openvino/README.md#video-benchmark).

## Repository Layout

```text
.
|-- configs/                 Shared experiment settings
|-- python/                  Python programs, dependencies, and documentation
|-- cpp/                     C++17, CMake, and C++ documentation
|-- docker/                  Reproducible container definitions
|-- web/                     Browser interface for the C++ HTTP server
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
only MOT17-04 is used, for non-commercial benchmarking.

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
