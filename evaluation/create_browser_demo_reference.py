"""Run the C++ ONNX Runtime detector on COCO images for the browser demo check.

The browser demo (browser-demo/) reimplements preprocessing and
post-processing in JavaScript. This script records what the C++ detector
finds on the same images, so browser-demo/compare.html can check that both
give the same boxes and scores.

Build the C++ programs first (see cpp/README.md):

    cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
    cmake --build cpp/build -j

Images are taken in sorted file-name order, like evaluate_coco_person.
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTOR = PROJECT_ROOT / "cpp/build/detect_person_image"
IMAGE_DIRECTORY = PROJECT_ROOT / "datasets/coco/val2017"
MODEL_FILE = PROJECT_ROOT / "models/yolo11n/yolo11n.onnx"
OUTPUT_FILE = PROJECT_ROOT / "outputs/browser-demo/cpp_reference.json"

DETECTION_LINE = re.compile(
    r"person confidence=([\d.]+) "
    r"bbox=\[([\d.]+), ([\d.]+), ([\d.]+), ([\d.]+)\]"
)
COUNT_LINE = re.compile(r"^Detections: (\d+)$", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    """Parse the image directory, image count, and output path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIRECTORY)
    parser.add_argument("--limit", type=int, default=50, help="number of images")
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def detect(image: Path, model: Path, annotated: Path) -> list[dict]:
    """Run the C++ detector on one image and parse its printed detections."""
    completed = subprocess.run(
        [str(DETECTOR), str(image), str(annotated), str(model)],
        check=True,
        capture_output=True,
        text=True,
    )
    detections = [
        dict(zip(("confidence", "x", "y", "width", "height"), map(float, match)))
        for match in DETECTION_LINE.findall(completed.stdout)
    ]
    count = COUNT_LINE.search(completed.stdout)
    if count is None or int(count.group(1)) != len(detections):
        raise RuntimeError(f"Could not parse the detector output for {image}")
    return detections


def main() -> None:
    """Write the C++ detections for the first images to a JSON file."""
    args = parse_args()
    if not DETECTOR.is_file():
        raise SystemExit(f"C++ detector not found: {DETECTOR}")
    if not args.model.is_file():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.image_dir.is_dir():
        raise SystemExit(f"Image directory not found: {args.image_dir}")

    images = sorted(args.image_dir.glob("*.jpg"))[: args.limit]
    if not images:
        raise SystemExit(f"No JPEG images found in {args.image_dir}")

    results = []
    with tempfile.TemporaryDirectory() as temporary:
        annotated = Path(temporary) / "annotated.jpg"
        for index, image in enumerate(images, start=1):
            detections = detect(image, args.model, annotated)
            results.append({
                "image": image.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "detections": detections,
            })
            print(f"{index}/{len(images)} {image.name}: {len(detections)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "runtime": "ONNX Runtime C++",
                "model": args.model.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "images": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    total = sum(len(item["detections"]) for item in results)
    print(f"Saved {total} detections on {len(results)} images: {args.output}")


if __name__ == "__main__":
    main()
