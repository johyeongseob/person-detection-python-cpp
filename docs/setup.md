# Setup

The data, model, and configuration shared by every pipeline. Commands for each
runtime are in [`python/README.md`](../python/README.md),
[`cpp/README.md`](../cpp/README.md),
[`cpp/openvino/README.md`](../cpp/openvino/README.md), and, for the ROS 2
nodes of Phase 3, [`ros2/README.md`](../ros2/README.md). Run all commands from
the repository root.

## Environment

The Python and ONNX Runtime CPU pipelines use WSL 2 with Ubuntu 22.04. The
OpenVINO iGPU pipeline uses Ubuntu 24.04 for Intel Arc B390 compute-runtime
support. Clone the repository and enter it from WSL:

```bash
git clone https://github.com/johyeongseob/person-detection-python-cpp.git
cd person-detection-python-cpp
```

## COCO val2017

Phase 1 evaluation and the browser demo check use the COCO val2017 images and
annotations:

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

The video datasets for Phase 2 are prepared in
[`cpp/openvino/README.md`](../cpp/openvino/README.md#video-benchmark).

## YOLO11n

The official Ultralytics YOLO11n weights are used without further training.
Model files are ignored by Git. This script creates `.venv`, installs the
pinned Python dependencies, downloads the weights, and exports them to ONNX:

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

## Configuration

All runtimes share one configuration file,
[`configs/yolo11n/person_detection.yaml`](../configs/yolo11n/person_detection.yaml).
It defines the model and dataset paths, input size, detection and evaluation
thresholds, maximum detections, and output directories. Backend-specific model
paths and devices are stored alongside these common settings.
