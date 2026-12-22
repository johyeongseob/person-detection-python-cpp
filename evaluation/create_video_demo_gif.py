"""Combine four annotated sample videos into a 2x2 README demo GIF.

Create the annotated videos first, one per Intel sample video:

    bash scripts/prepare_video_samples.sh
    ./cpp/build-openvino/annotate_person_video_openvino \\
        datasets/videos/intel_sample_videos/people-detection.mp4

The sample videos are from https://github.com/intel-iot-devkit/sample-videos
(CC BY 4.0). A clip of each video is scaled to one tile, the four tiles are
stacked into a 2x2 grid with ffmpeg, and the GIF uses a palette generated from
the clip for better colors.
"""

import argparse
import shutil
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIRECTORY = PROJECT_ROOT / "outputs/yolo11n/videos"
OUTPUT_FILE = PROJECT_ROOT / "images/video_demo.gif"

# (annotated video, clip start in seconds), in grid order:
# top left, top right, bottom left, bottom right.
CLIPS = (
    ("classroom_openvino_gpu.mp4", 3.0),
    ("worker-zone-detection_openvino_gpu.mp4", 34.5),
    ("people-detection_openvino_gpu.mp4", 27.5),
    ("person-bicycle-car-detection_openvino_gpu.mp4", 1.0),
)


def parse_args() -> argparse.Namespace:
    """Parse GIF length, frame rate, tile size, and paths."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-dir", type=Path, default=VIDEO_DIRECTORY)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--seconds", type=float, default=6.0, help="clip length")
    parser.add_argument("--fps", type=int, default=10, help="GIF frame rate")
    parser.add_argument("--tile-width", type=int, default=480,
                        help="width of each tile; height keeps 16:9")
    return parser.parse_args()


def build_command(args: argparse.Namespace) -> list[str]:
    """Build one ffmpeg command for the clips, the grid, and the palette."""
    if args.seconds <= 0 or args.fps <= 0 or args.tile_width <= 0:
        raise SystemExit("--seconds, --fps, and --tile-width must be positive")
    width = args.tile_width // 2 * 2
    height = round(width * 9 / 16) // 2 * 2

    command = ["ffmpeg", "-v", "error", "-y"]
    filters = []
    for index, (name, start) in enumerate(CLIPS):
        video = args.video_dir / name
        if not video.is_file():
            raise SystemExit(
                f"Annotated video not found: {video}\n"
                "Run cpp/build-openvino/annotate_person_video_openvino first."
            )
        command += ["-ss", f"{start}", "-t", f"{args.seconds}", "-i", str(video)]
        filters.append(
            f"[{index}:v]fps={args.fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1[v{index}]"
        )
    filters.append(
        "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,split[a][b]"
    )
    filters.append("[a]palettegen=stats_mode=diff[palette]")
    filters.append("[b][palette]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    command += ["-filter_complex", ";".join(filters), "-loop", "0", str(args.output)]
    return command


def main() -> None:
    args = parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found. Install it with: sudo apt install ffmpeg")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_command(args), check=True)
    size_mb = args.output.stat().st_size / 1_000_000
    print(f"Saved: {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
