"""Draw MOT17-04 ground-truth pedestrians on the native 1080p frames as an MP4.

Boxes are drawn on the original JPEG frames (not on the encoded MP4) so the
reference video is compressed only once, with the same H.264 settings as
MOT17-04_1080p.mp4. Run scripts/prepare_video_mot17.py first.

MOT17 gt.txt columns:
    frame, id, x, y, width, height, considered, class, visibility
Only class 1 (pedestrian) rows with considered == 1 are drawn; these are the
boxes used for evaluation.
"""

import subprocess
import sys
from collections import defaultdict
from configparser import ConfigParser
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from visualization import BOX_THICKNESS, GROUND_TRUTH_COLOR  # noqa: E402


SEQUENCE_DIRECTORY = PROJECT_ROOT / "datasets/videos/mot17/MOT17-04-FRCNN"
OUTPUT_PATH = PROJECT_ROOT / "datasets/videos/mot17/MOT17-04_1080p_gt.mp4"
PEDESTRIAN_CLASS = 1


def load_ground_truth() -> dict[int, list[tuple[float, float, float, float]]]:
    boxes: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for line in (SEQUENCE_DIRECTORY / "gt/gt.txt").read_text().splitlines():
        frame, _, x, y, width, height, considered, class_id, _ = line.split(",")
        if int(class_id) == PEDESTRIAN_CLASS and int(considered) == 1:
            boxes[int(frame)].append(
                (float(x), float(y), float(width), float(height))
            )
    return boxes


def main() -> None:
    parser = ConfigParser()
    parser.read(SEQUENCE_DIRECTORY / "seqinfo.ini")
    frame_rate = parser.getint("Sequence", "frameRate")
    frame_count = parser.getint("Sequence", "seqLength")
    width = parser.getint("Sequence", "imWidth")
    height = parser.getint("Sequence", "imHeight")

    boxes = load_ground_truth()
    per_frame = [len(boxes[index]) for index in range(1, frame_count + 1)]
    print(
        f"Ground-truth pedestrians: {sum(per_frame)} boxes, per frame "
        f"min/mean/max {min(per_frame)}/"
        f"{sum(per_frame) / frame_count:.1f}/{max(per_frame)}"
    )

    encoder = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-framerate", str(frame_rate),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-g", str(frame_rate), "-bf", "2", "-pix_fmt", "yuv420p",
            "-an", "-movflags", "+faststart", str(OUTPUT_PATH),
        ],
        stdin=subprocess.PIPE,
    )
    assert encoder.stdin is not None
    for index in range(1, frame_count + 1):
        frame = cv2.imread(str(SEQUENCE_DIRECTORY / f"img1/{index:06d}.jpg"))
        if frame is None:
            raise SystemExit(f"Failed to read frame {index}.")
        for x, y, box_width, box_height in boxes[index]:
            cv2.rectangle(
                frame,
                (round(x), round(y)),
                (round(x + box_width), round(y + box_height)),
                GROUND_TRUTH_COLOR,
                BOX_THICKNESS,
            )
        cv2.putText(
            frame,
            f"GT  frame {index}/{frame_count}  persons {len(boxes[index])}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            GROUND_TRUTH_COLOR,
            3,
            cv2.LINE_AA,
        )
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding the ground-truth video.")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
