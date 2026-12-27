# Phase 1: Image Detection on COCO, Details

How the image detectors were evaluated. The summary table is in the
[README](../README.md#phase-1-image-detection-on-coco), and commands are in
[`cpp/README.md`](../cpp/README.md) and
[`cpp/openvino/README.md`](../cpp/openvino/README.md).

## Model

The model is the official Ultralytics YOLO11n (`yolo11n.pt`), used without
further training. The same weights run in all four detectors:

| Detector | Model file | How it is made |
| --- | --- | --- |
| PyTorch CPU | `yolo11n.pt` | Downloaded by Ultralytics |
| ONNX Runtime CPU | `yolo11n.onnx` | Exported by Ultralytics: input 640 x 640, opset 12, no NMS in the model ([`scripts/prepare_yolo11n.sh`](../scripts/prepare_yolo11n.sh)) |
| OpenVINO CPU and iGPU | `yolo11n.xml` | Converted from the ONNX model and saved as FP32, not compressed to FP16 ([`scripts/prepare_yolo11n_openvino.py`](../scripts/prepare_yolo11n_openvino.py)) |

## Evaluation Setup

| Item | Setting |
| --- | --- |
| Dataset | COCO val2017, all 5,000 images, `person` category only |
| Scoring | Official COCO evaluation (`pycocotools`) |
| Detection | Input size 640, batch size 1, confidence 0.001, NMS IoU 0.70, at most 100 detections per image |
| Warm-up | 10 iterations for the C++ detectors; none for Python |
| Hardware | Intel Core Ultra X7 358H (Arc B390 iGPU), AC power, Windows *Best performance* mode |
| PyTorch CPU | Python 3.12.3, PyTorch 2.13.0 (CPU), Ultralytics 8.4.114 |
| ONNX Runtime CPU | ONNX Runtime 1.23.2, OpenCV 4.6.0 |
| OpenVINO CPU and iGPU | OpenVINO 2026.2.1, OpenCV 4.6.0 |
| OS | WSL 2, Ubuntu 24.04 |

The low confidence threshold of 0.001 is the usual setting for COCO AP: it
keeps low-score boxes so the precision-recall curve is complete. The demos and
the video benchmarks use 0.25.

## Metrics

- **Person AP@[0.50:0.95]:** COCO average precision over IoU thresholds 0.50
  to 0.95, for the `person` category.
- **Model latency:** the time of the model call alone, the mean over 5,000
  images. Python uses the inference time Ultralytics reports; the C++
  detectors time the ONNX Runtime `Run()` call or the OpenVINO `infer()` call.
  Image reading, preprocessing, and postprocessing are not included.
- **End-to-end throughput:** images divided by the wall time of the whole
  loop: reading each image, preprocessing, inference, and postprocessing.

Model latency on the iGPU is 8.30x lower than PyTorch on the CPU, but
end-to-end throughput is only 3.35x higher, because reading, resizing, and
postprocessing still run on the CPU.

| Detector | Model latency (mean) | Model latency (p50) | Model latency (p95) | End-to-end throughput |
| --- | ---: | ---: | ---: | ---: |
| PyTorch CPU | 25.38 ms | 24.75 ms | 34.37 ms | 34.35 img/s |
| ONNX Runtime CPU | 19.57 ms | 18.56 ms | 25.97 ms | 34.93 img/s |
| OpenVINO CPU | 16.69 ms | 13.98 ms | 30.41 ms | 41.57 img/s |
| OpenVINO iGPU | 3.06 ms | 3.03 ms | 3.47 ms | 114.90 img/s |

## Accuracy

| Metric | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO iGPU |
| --- | ---: | ---: | ---: | ---: |
| AP@[0.50:0.95] | 0.5292 | 0.5338 | 0.5338 | 0.5339 |
| AP@0.50 | 0.7679 | 0.7732 | 0.7732 | 0.7728 |
| AP@0.75 | 0.5659 | 0.5699 | 0.5699 | 0.5697 |
| AR@100 | 0.6476 | 0.6488 | 0.6488 | 0.6489 |
| Predictions | 129,074 | 128,230 | 128,230 | 128,076 |

The three C++ detectors share the same preprocessing and postprocessing and
agree to within 0.0001 AP. They score 0.0046 AP higher than PyTorch. The
inputs differ: Ultralytics pads each image only to a multiple of 32 (for
example 640 x 480), while the C++ detectors pad every image to 640 x 640. The
effect of this difference was not measured on its own.

## Result Files

The metrics above are stored in [`results/yolo11n/`](../results/yolo11n/):
one file per detector (`python_`, `cpp_`, `openvino_cpu_`, and
`openvino_gpu_coco_person_metrics.json`). All four were measured on the same
day with OpenVINO 2026.2.1 and the detector code from before the Phase 2
video work.
