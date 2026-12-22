"""Convert models/yolo11n/yolo11n.onnx to the OpenVINO IR used by the C++ detectors.

Run scripts/prepare_yolo11n.sh first to create the ONNX model, then install the
OpenVINO Python package that matches the C++ runtime:

    .venv/bin/python -m pip install openvino==2026.5.0
    .venv/bin/python scripts/prepare_yolo11n_openvino.py

The IR keeps the static [1, 3, 640, 640] FP32 input checked by
openvino_person_detector.cpp and stores FP32 weights, so it matches the ONNX
model used by ONNX Runtime.

It also records model_info metadata for DL Streamer's gvadetect. The C++
detectors ignore it and do their own preprocessing. gvadetect reads it to
select YOLO11 post-processing and to prepare its input the same way: letterbox
with gray (114) padding, BGR to RGB, and pixel values divided by 255. Without
the input fields, gvadetect feeds raw 0-255 pixels and the output is invalid.
The keys follow the model_info used by Ultralytics' OpenVINO export.
"""

import ast
from pathlib import Path

import openvino as ov


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ONNX_MODEL = PROJECT_ROOT / "models/yolo11n/yolo11n.onnx"
IR_MODEL = PROJECT_ROOT / "models/yolo11n/openvino/yolo11n.xml"
EXPECTED_INPUT_SHAPE = [1, 3, 640, 640]

# Same thresholds as the C++ detectors.
CONFIDENCE_THRESHOLD = "0.25"
IOU_THRESHOLD = "0.7"


def main() -> None:
    if not ONNX_MODEL.is_file():
        raise SystemExit(
            f"ONNX model not found: {ONNX_MODEL}\n"
            "Run scripts/prepare_yolo11n.sh first."
        )

    model = ov.convert_model(str(ONNX_MODEL))

    # Ultralytics stores the class names as a Python dict literal.
    names = ast.literal_eval(model.get_rt_info(["framework", "names"]).astype(str))
    labels = " ".join(names[index].replace(" ", "_") for index in sorted(names))
    model_info = {
        "model_type": "yolo_v11",
        "labels": labels,
        "resize_type": "fit_to_window_letterbox",
        "pad_value": "114",
        "reverse_input_channels": "YES",
        "scale_values": "255",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
    }
    for key, value in model_info.items():
        model.set_rt_info(value, ["model_info", key])

    IR_MODEL.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(IR_MODEL), compress_to_fp16=False)

    saved = ov.Core().read_model(str(IR_MODEL))
    input_shape = list(saved.input().get_shape())
    if input_shape != EXPECTED_INPUT_SHAPE:
        raise SystemExit(f"Unexpected input shape: {input_shape}")
    if saved.input().get_element_type() != ov.Type.f32:
        raise SystemExit("The IR input must be FP32.")

    print(f"OpenVINO IR ready: {IR_MODEL}")
    print(f"  input:         {input_shape} f32")
    print(f"  output:        {list(saved.output().get_shape())}")
    for key in ("model_type", "resize_type", "scale_values", "iou_threshold"):
        value = saved.get_rt_info(["model_info", key]).astype(str)
        print(f"  {key + ':':<15}{value}")
    print(f"  OpenVINO:      {ov.get_version()}")


if __name__ == "__main__":
    main()
