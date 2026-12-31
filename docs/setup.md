# Setup

The data, model, and configuration shared by every pipeline. Commands for each
runtime are in [`python/README.md`](../python/README.md),
[`cpp/README.md`](../cpp/README.md),
[`cpp/openvino/README.md`](../cpp/openvino/README.md), and, for the ROS 2
nodes of Phase 3, [`ros2/README.md`](../ros2/README.md). Run all commands from
the repository root.

## Environment

All pipelines use WSL 2 with Ubuntu 24.04, which the OpenVINO iGPU pipeline
needs for Intel Arc B390 compute-runtime support. Clone the repository and
enter it from WSL:

```bash
git clone https://github.com/johyeongseob/person-detection-python-cpp.git
cd person-detection-python-cpp
```

## YOLO11n

The official Ultralytics YOLO11n weights are used without further training.
This script creates `.venv`, installs the pinned Python dependencies,
downloads the weights, and exports them to ONNX:

```bash
bash scripts/prepare_yolo11n.sh
```

For the OpenVINO iGPU pipeline, convert the ONNX model to OpenVINO IR:

```bash
.venv/bin/python -m pip install openvino==2026.5.0
.venv/bin/python scripts/prepare_yolo11n_openvino.py
```

The model locations are:

```text
models/yolo11n/yolo11n.pt      PyTorch model for Python
models/yolo11n/yolo11n.onnx    ONNX model for ONNX Runtime C++ and the browser demo
models/yolo11n/openvino/       OpenVINO IR model and metadata
```

## COCO val2017

Phase 1 evaluation uses the COCO val2017 images and annotations:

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

## Videos

The Phase 2 video benchmark and the Phase 3 ROS 2 nodes use MOT17-04. The
script fetches only the MOT17-04 frames from the official MOT17 archive and
encodes them at 1080p, 720p, and 480p. It uses the `.venv` created above:

```bash
sudo apt install -y ffmpeg
.venv/bin/python -m pip install remotezip
.venv/bin/python scripts/prepare_video_mot17.py
```

The Phase 2 demo GIF and the browser demo use four Intel sample videos:

```bash
bash scripts/prepare_video_samples.sh
```

The video locations are:

```text
datasets/videos/mot17/                 MOT17-04 at 1080p, 720p, and 480p
datasets/videos/intel_sample_videos/   Intel sample videos
```

MOT17 is licensed under CC BY-NC-SA 3.0 and the Intel sample videos under
CC BY 4.0.

## Configuration

All runtimes share one configuration file,
[`configs/yolo11n/person_detection.yaml`](../configs/yolo11n/person_detection.yaml).
It defines the model and dataset paths, input size, detection and evaluation
thresholds, maximum detections, and output directories. Backend-specific model
paths and devices are stored alongside these common settings.
