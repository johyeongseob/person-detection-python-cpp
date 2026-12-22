"""Plot video pipeline throughput by resolution from the result JSON files."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results/yolo11n/video"
OUTPUT_PATH = PROJECT_ROOT / "images/video_throughput.png"
RESOLUTIONS = ("480p", "720p", "1080p")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_SECONDARY, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"

# (label, result-file suffix, color, line style, marker)
PIPELINES = (
    ("C. Async, THROUGHPUT hint, 4 requests", "gstreamer_asyncauto_throughput", BLUE, "-", "o"),
    ("D. DL Streamer, THROUGHPUT hint", "dlstreamer_throughput", ORANGE, "-", "s"),
    ("C. Async, 2 requests", "gstreamer_async2", BLUE, ":", "o"),
    ("D. DL Streamer, default", "dlstreamer", ORANGE, ":", "s"),
    ("B. GStreamer, sequential", "gstreamer", YELLOW, "-", "^"),
    ("A. OpenCV, sequential", "opencv", AQUA, "-", "D"),
)


def parse_args() -> argparse.Namespace:
    """Parse the result folder and the output image path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def mean_fps(results: Path, resolution: str, suffix: str) -> float:
    path = results / f"MOT17-04_{resolution}_{suffix}_openvino_gpu.json"
    return json.loads(path.read_text())["summary"]["mean_fps"]


def main() -> None:
    args = parse_args()
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": AXIS,
                         "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY})
    figure, axes = plt.subplots(figsize=(9, 5.4), dpi=150)
    positions = range(len(RESOLUTIONS))

    for label, suffix, color, style, marker in PIPELINES:
        values = [mean_fps(args.results, resolution, suffix) for resolution in RESOLUTIONS]
        axes.plot(positions, values, color=color, linestyle=style, linewidth=2,
                  marker=marker, markersize=7, markeredgecolor="white",
                  markeredgewidth=1.5, label=label, solid_capstyle="round")
        axes.annotate(f"{values[-1]:.0f}", (positions[-1], values[-1]),
                      xytext=(10, 0), textcoords="offset points",
                      va="center", fontsize=10, color=INK)

    axes.set_xticks(list(positions), RESOLUTIONS)
    axes.set_xlim(-0.2, len(RESOLUTIONS) - 0.65)
    axes.set_ylim(0, 700)
    axes.set_ylabel("Throughput (frames per second)", color=INK_SECONDARY)
    axes.set_title("YOLO11n person detection on MOT17-04, Intel Arc B390 iGPU",
                   color=INK, fontsize=12, loc="left", pad=12)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="y", length=0)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2,
                frameon=False, fontsize=10, handlelength=2.6, labelcolor=INK_SECONDARY)

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, facecolor="white")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
