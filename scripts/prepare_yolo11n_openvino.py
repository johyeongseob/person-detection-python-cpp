"""Convert models/yolo11n/yolo11n.onnx to the OpenVINO IR used by the C++ detectors.

Run scripts/prepare_yolo11n.sh first to create the ONNX model, then install the
OpenVINO Python package that matches the C++ runtime:

    .venv/bin/python -m pip install openvino==2026.2.1
    .venv/bin/python scripts/prepare_yolo11n_openvino.py

The IR keeps the static [1, 3, 640, 640] FP32 input checked by
openvino_person_detector.cpp and stores FP32 weights, so it matches the ONNX
model used by ONNX Runtime. It also records model_info/model_type=yolo_v11,
which DL Streamer's gvadetect needs to select YOLO11 post-processing
(approach from open-edge-platform/metro-ai-suite convert_yolo_ov.py,
Apache-2.0).
"""

from pathlib import Path

import openvino as ov


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ONNX_MODEL = PROJECT_ROOT / "models/yolo11n/yolo11n.onnx"
IR_MODEL = PROJECT_ROOT / "models/yolo11n/openvino/yolo11n.xml"
EXPECTED_INPUT_SHAPE = [1, 3, 640, 640]


def main() -> None:
    if not ONNX_MODEL.is_file():
        raise SystemExit(
            f"ONNX model not found: {ONNX_MODEL}\n"
            "Run scripts/prepare_yolo11n.sh first."
        )

    model = ov.convert_model(str(ONNX_MODEL))
    model.set_rt_info("yolo_v11", ["model_info", "model_type"])

    IR_MODEL.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(IR_MODEL), compress_to_fp16=False)

    saved = ov.Core().read_model(str(IR_MODEL))
    input_shape = list(saved.input().get_shape())
    if input_shape != EXPECTED_INPUT_SHAPE:
        raise SystemExit(f"Unexpected input shape: {input_shape}")
    if saved.input().get_element_type() != ov.Type.f32:
        raise SystemExit("The IR input must be FP32.")

    print(f"OpenVINO IR ready: {IR_MODEL}")
    print(f"  input:      {input_shape} f32")
    print(f"  output:     {list(saved.output().get_shape())}")
    print(
        "  model_type: "
        f"{saved.get_rt_info(['model_info', 'model_type']).astype(str)}"
    )
    print(f"  OpenVINO:   {ov.get_version()}")


if __name__ == "__main__":
    main()
