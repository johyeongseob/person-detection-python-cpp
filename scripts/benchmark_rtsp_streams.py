"""Measure how many RTSP camera streams one iGPU keeps up with.

For each stream count N, this starts N looped MOT17-04 streams with
scripts/stream_rtsp.sh (paths cam0 ... camN-1), then runs N copies of a
pipeline at once, one process per camera:

    C  cpp/build-openvino/detect_person_video_openvino, GStreamer input and
       asynchronous inference (THROUGHPUT hint, OpenVINO's optimal requests)
    D  scripts/benchmark_video_dlstreamer.py, DL Streamer gvadetect
       (THROUGHPUT hint)

A stream count passes when every stream keeps at least 29.5 fps and no stream
misses a frame. Each measurement waits --cooldown seconds first, as in the
file-input benchmark, and saves a summary with per-stream fps, missed frames,
latency (from a frame's arrival to its detections) and CPU use under
results/yolo11n/video/rtsp_streams/.

MediaMTX must already be running on port 8554; start it from its own folder
(it writes TLS files to the current directory):

    cd ~/tools/mediamtx && ./mediamtx
    python3 scripts/benchmark_rtsp_streams.py --pipeline C --streams 1,2,4,8

Only the standard library is used, so the system python3 works. Each pipeline
process is started in its own environment (OpenVINO or DL Streamer).
"""

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results/yolo11n/video/rtsp_streams"
RTSP_HOST = "127.0.0.1"
RTSP_PORT = 8554
OPENVINO_SETUP = "/opt/intel/openvino/setupvars.sh"
DLSTREAMER_SETUP = "/opt/intel/dlstreamer/scripts/setup_dls_env.sh"
DEFAULT_MEDIAMTX = Path.home() / "tools/mediamtx/mediamtx"

MIN_FPS = 29.5
# Frames DL Streamer skips at the start of a stream while gvadetect compiles
# the model (see STREAM_WARMUP_FRAMES in benchmark_video_dlstreamer.py). D
# processes this many extra frames, so both pipelines time the same count.
DLSTREAMER_WARMUP_FRAMES = 90
# Gap between starting the publishers, so the cameras' frames do not all
# arrive at the same instant.
PUBLISHER_GAP_SECONDS = 0.2
PUBLISHER_SETTLE_SECONDS = 3.0

DESCRIPTIONS = {
    "C": "Stage C: GStreamer (avdec_h264 + queue + appsink) + asynchronous OpenVINO "
         "inference (THROUGHPUT hint), one process per stream",
    "D": "Stage D: GStreamer (avdec_h264 + queue) + DL Streamer gvadetect "
         "(THROUGHPUT hint), one process per stream",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", choices=["C", "D"], required=True)
    parser.add_argument("--streams", required=True,
                        help="comma-separated stream counts, e.g. 1,2,4,8")
    parser.add_argument("--resolution", choices=["480p", "720p", "1080p"], default="1080p")
    parser.add_argument("--frames", type=int, default=1050,
                        help="timed frames per stream (default 1050, one loop of MOT17-04)")
    parser.add_argument("--cooldown", type=int, default=75,
                        help="seconds to rest before each stream count (default 75)")
    parser.add_argument("--mediamtx", default=str(DEFAULT_MEDIAMTX),
                        help="MediaMTX binary, only used to record its version")
    parser.add_argument("--no-save", action="store_true", help="do not write result JSON files")
    args = parser.parse_args()
    try:
        args.stream_counts = [int(value) for value in args.streams.split(",")]
    except ValueError:
        parser.error("--streams must be comma-separated integers")
    if any(count < 1 for count in args.stream_counts) or args.frames < 1 or args.cooldown < 0:
        parser.error("stream counts and --frames must be >= 1, --cooldown >= 0")
    return args


def server_running() -> bool:
    with socket.socket() as connection:
        connection.settimeout(1.0)
        return connection.connect_ex((RTSP_HOST, RTSP_PORT)) == 0


def mediamtx_version(binary: str) -> str | None:
    try:
        output = subprocess.run([binary, "--version"], capture_output=True, text=True,
                                timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return output or None


def pipeline_command(args: argparse.Namespace, url: str, output: Path) -> str:
    if args.pipeline == "C":
        return (f"source {OPENVINO_SETUP} >/dev/null 2>&1; "
                f"exec cpp/build-openvino/detect_person_video_openvino {url} "
                "--source gstreamer --requests 0 --hint THROUGHPUT "
                f"--frames {args.frames} --runs 1 --output {output}")
    return (f"source {DLSTREAMER_SETUP} >/dev/null 2>&1; "
            f"exec python3 scripts/benchmark_video_dlstreamer.py {url} --hint THROUGHPUT "
            f"--frames {args.frames + DLSTREAMER_WARMUP_FRAMES} "
            f"--warmup {DLSTREAMER_WARMUP_FRAMES} --runs 1 --no-count --output {output}")


def start_publishers(args: argparse.Namespace, count: int, folder: Path) -> list:
    publishers = []
    for index in range(count):
        log = open(folder / f"publisher{index}.log", "w")
        # stream_rtsp.sh execs ffmpeg, so terminating this process stops it.
        publishers.append(subprocess.Popen(
            ["bash", "scripts/stream_rtsp.sh", args.resolution, f"cam{index}"],
            stdout=log, stderr=subprocess.STDOUT))
        time.sleep(PUBLISHER_GAP_SECONDS)
    time.sleep(PUBLISHER_SETTLE_SECONDS)
    failed = [index for index, process in enumerate(publishers) if process.poll() is not None]
    if failed:
        stop(publishers)
        raise SystemExit(f"Publisher(s) {failed} stopped; see {folder}/publisher*.log")
    return publishers


def stop(processes: list) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def tail(path: Path, lines: int = 15) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def measure(args: argparse.Namespace, count: int) -> dict:
    folder = Path(tempfile.mkdtemp(prefix="rtsp_streams_"))
    publishers = start_publishers(args, count, folder)
    workers = []
    try:
        for index in range(count):
            url = f"rtsp://{RTSP_HOST}:{RTSP_PORT}/cam{index}"
            log = open(folder / f"stream{index}.log", "w")
            workers.append(subprocess.Popen(
                ["bash", "-c", pipeline_command(args, url, folder / f"stream{index}.json")],
                stdout=log, stderr=subprocess.STDOUT))
        for index, worker in enumerate(workers):
            if worker.wait() != 0:
                raise SystemExit(f"Stream {index} failed:\n{tail(folder / f'stream{index}.log')}")
    finally:
        stop(workers)
        stop(publishers)

    per_stream = []
    for index in range(count):
        result = json.loads((folder / f"stream{index}.json").read_text())
        latency = result["stage_times"]["latency"]
        per_stream.append({
            "stream": f"cam{index}",
            "fps": result["runs"]["fps"][0],
            "missed_frames": result["runs"]["missed_frames"][0],
            "latency_mean_ms": latency["mean_ms"],
            "latency_p95_ms": latency["p95_ms"],
            "latency_max_ms": latency["max_ms"],
            "cpu_cores_used": result["runs"]["cpu_cores_used"][0],
        })
    environment = result.get("environment", {})
    shutil.rmtree(folder)
    return {"per_stream": per_stream, "environment": environment}


def summarize(per_stream: list) -> dict:
    fps = [stream["fps"] for stream in per_stream]
    missed = sum(stream["missed_frames"] for stream in per_stream)
    return {
        "passed": min(fps) >= MIN_FPS and missed == 0,
        "min_fps": min(fps),
        "mean_fps": statistics.mean(fps),
        "missed_frames": missed,
        "latency_mean_ms": statistics.mean(stream["latency_mean_ms"] for stream in per_stream),
        "latency_p95_ms": max(stream["latency_p95_ms"] for stream in per_stream),
        "latency_max_ms": max(stream["latency_max_ms"] for stream in per_stream),
        "cpu_cores_used": sum(stream["cpu_cores_used"] for stream in per_stream),
    }


def main() -> None:
    args = parse_args()
    if not server_running():
        raise SystemExit(f"No RTSP server on port {RTSP_PORT}. "
                         "Start MediaMTX first: cd ~/tools/mediamtx && ./mediamtx")
    os.chdir(PROJECT_ROOT)
    server_version = mediamtx_version(args.mediamtx)

    for count in args.stream_counts:
        print(f"\n== Pipeline {args.pipeline}, {count} stream(s): resting {args.cooldown} s",
              flush=True)
        time.sleep(args.cooldown)
        measured = measure(args, count)
        summary = summarize(measured["per_stream"])
        print(f"{'PASS' if summary['passed'] else 'FAIL'}: min {summary['min_fps']:.2f} fps, "
              f"{summary['missed_frames']} missed frames, latency mean "
              f"{summary['latency_mean_ms']:.1f} ms, worst p95 {summary['latency_p95_ms']:.1f} ms, "
              f"max {summary['latency_max_ms']:.1f} ms, CPU {summary['cpu_cores_used']:.2f} cores",
              flush=True)
        if args.no_save:
            continue
        report = {
            "pipeline": {"name": args.pipeline, "description": DESCRIPTIONS[args.pipeline]},
            "input": {
                "video": f"datasets/videos/mot17/MOT17-04_{args.resolution}.mp4",
                "streams": count,
                "transport": "RTSP over TCP from MediaMTX, each stream looped with "
                             "ffmpeg -re -c copy (scripts/stream_rtsp.sh)",
                "timed_frames_per_stream": args.frames,
            },
            "criteria": f"every stream >= {MIN_FPS} fps and no missed frames",
            "summary": summary,
            "per_stream": measured["per_stream"],
            "environment": {**measured["environment"], "mediamtx": server_version},
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output = RESULTS_DIR / (f"MOT17-04_{args.resolution}_{args.pipeline.lower()}_"
                                f"{count}streams_openvino_gpu.json")
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved: {output.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
