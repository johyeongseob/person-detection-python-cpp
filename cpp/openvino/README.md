# OpenVINO C++ Backend

This directory contains the OpenVINO C++ implementation targeting the Intel
Arc B390 integrated GPU on Ubuntu 24.04 under WSL 2.

## Environment

- WSL 2
- **Ubuntu 24.04**
- Intel Arc B390 integrated GPU
- OpenVINO C++ Runtime
- Intel OpenCL/Level Zero compute runtime

Start Ubuntu 24.04 from PowerShell:

```powershell
wsl.exe -d Ubuntu-24.04
```

Enter the project and initialize the OpenVINO environment before configuring,
building, or running the C++ programs:

```bash
cd /mnt/c/Users/YOUR_WINDOWS_USERNAME/Desktop/detection
source /opt/intel/openvino_2026/setupvars.sh
```

This command applies the OpenVINO CMake and shared-library paths to the current
shell. It does not reinstall OpenVINO.

GPU availability must first be verified through the Intel compute runtime:

```bash
clinfo -l
```

Then configure, build, and run the OpenVINO device query:

```bash
cmake -S cpp/openvino -B cpp/build-openvino -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-openvino -j
./cpp/build-openvino/list_openvino_devices
```

The output must list an OpenVINO `GPU` device before a benchmark is accepted.

## Single-image Detection

The default command runs YOLO11n person detection on COCO image `139` using
the OpenVINO IR model and Intel iGPU:

```bash
./cpp/build-openvino/detect_person_image_openvino
```

Default model and output paths:

```text
models/yolo11n/openvino/yolo11n.xml
outputs/yolo11n/images/openvino_gpu_139_person.jpg
```

The image, output, and model paths can be overridden in that order:

```bash
./cpp/build-openvino/detect_person_image_openvino \
  datasets/coco/val2017/000000000139.jpg \
  outputs/yolo11n/images/openvino_gpu_139_person.jpg \
  models/yolo11n/openvino/yolo11n.xml
```

## Files

```text
cpp/openvino/
|-- CMakeLists.txt
|-- include/
|   `-- openvino_person_detector.hpp
|-- src/
|   |-- list_openvino_devices.cpp
|   |-- openvino_person_detector.cpp
|   |-- detect_person_image_openvino.cpp
|   |-- detect_person_video_openvino.cpp
|   `-- evaluate_coco_person_openvino.cpp
`-- README.md
```

The device query, single-image detector, video benchmark, and full COCO
evaluator are implemented.

OpenVINO build artifacts are generated separately from the ONNX Runtime
build:

```text
cpp/build/             ONNX Runtime CPU build
cpp/build-openvino/    OpenVINO iGPU build
```

## COCO Evaluation

Run a 10-image smoke test:

```bash
./cpp/build-openvino/evaluate_coco_person_openvino --limit 10
```

Run inference on all 5,000 COCO val2017 images:

```bash
./cpp/build-openvino/evaluate_coco_person_openvino
```

Calculate COCO person-detection metrics from the saved predictions:

```bash
python evaluation/evaluate_openvino_coco_person.py
```

Generated artifacts:

```text
outputs/yolo11n/openvino_gpu_coco_val2017_person_predictions.json
results/yolo11n/openvino_gpu_coco_person_metrics.json
```

Accuracy is calculated by the shared tools under `evaluation/`.

## Video Benchmark

The video benchmark also needs the GStreamer development packages:

```bash
sudo apt install -y ffmpeg libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav
```

Create the OpenVINO IR from the ONNX model, then download MOT17-04 and encode
it at 1080p, 720p, and 480p. Only the MOT17-04 files are fetched from the
official MOT17 archive:

```bash
bash scripts/prepare_yolo11n.sh
.venv/bin/python -m pip install openvino==2026.5.0 remotezip
.venv/bin/python scripts/prepare_yolo11n_openvino.py
.venv/bin/python scripts/prepare_video_mot17.py
```

Run the two pipelines on the iGPU. `--source opencv` decodes with OpenCV
`VideoCapture` (FFmpeg backend), and `--source gstreamer` decodes with a
GStreamer pipeline that hands frames to the detector through `appsink`:

```bash
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source opencv
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer
```

Pipeline C adds asynchronous inference. `--requests` sets how many infer
requests are kept in flight, and `--requests 0` uses the number OpenVINO
recommends for the chosen performance hint:

```bash
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer --requests 2
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer \
  --requests 0 --hint THROUGHPUT
```

Each command processes the video 3 times and prints per-stage times and frame
latency. The summary is saved as JSON, named after the pipeline:

```text
results/yolo11n/video/MOT17-04_1080p_opencv_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_async2_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_asyncauto_throughput_openvino_gpu.json
```

Other options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--device CPU\|GPU` | `GPU` | OpenVINO device |
| `--source opencv\|gstreamer` | `opencv` | Frame decoder |
| `--requests N` | `1` | Infer requests in flight; `1` is sequential, `0` is OpenVINO's recommendation |
| `--hint LATENCY\|THROUGHPUT` | device default | OpenVINO performance hint |
| `--runs N` | `3` | Number of measured runs |
| `--warmup N` | `10` | Warm-up inferences before measuring |
| `--output PATH` | derived from the video name | JSON output path |
| `--no-save` | off | Print the summary without saving JSON |

A ground-truth reference video for visual comparison can be created with:

```bash
.venv/bin/python evaluation/create_video_mot17_gt.py
```
