"""Benchmark person detection as ROS 2 nodes (Phase 3).

Every run uses the same three processes, so only the detector changes:

    video_publisher --/camera/image_raw--> detector --results--> latency_monitor

- video_publisher (ros2/) decodes the video with OpenCV and publishes each frame
  as a 1080p bgr8 sensor_msgs/Image. header.stamp is set right after decoding.
- The detector is one of:
    none  no detector: the monitor receives the frames themselves (R0). This is
          the cost of moving a frame through ROS 2.
    oep   the OpenVINO YOLOv8 node of Intel's Robotics AI Suite
          (ros-jazzy-openvino-yolov8), with this repository's YOLO11n IR
    ours  this repository's detector as a ROS 2 node (person_detector)
- latency_monitor (ros2/) records when each result arrives, reading
  header.stamp from the serialized message without deserializing it.

Measurement, as in the Phase 2 video benchmarks:
- The first --warmup frames are excluded, and so are the last --cooldown
  frames: when the stream ends, a lost fragment of one of the last 6 MB
  frames is resent only after the reliable writer's next heartbeat, which
  delayed the last frames by up to 1.2 s. A live camera never ends, so
  these frames are not counted.
- Throughput: results received divided by the time from the first timed
  frame's stamp to the last result's arrival.
- Latency: result arrival minus header.stamp, so from a decoded frame to its
  detections, including every ROS 2 transfer on the way.
- Missed frames: published frames whose result never arrived.
- CPU cores used: process CPU time divided by wall time, per process.
- --rate 30 paces frames like a camera; --rate 0 publishes as fast as possible.

Run from the repository root after building ros2/ with colcon:

    source /opt/ros/jazzy/setup.bash && source ros2/install/setup.bash
    python3 scripts/benchmark_ros2.py --detector oep --rate 30
"""

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = "datasets/videos/mot17/MOT17-04_1080p.mp4"
DEFAULT_MODEL = "models/yolo11n/openvino/yolo11n.xml"
RESULTS_DIR = "results/yolo11n/ros2"
WORK_DIR = "outputs/ros2"
PACKAGE_LIB = "ros2/install/person_detection_ros/lib/person_detection_ros"
OEP_NODE = "/opt/ros/jazzy/lib/yolo/yolo"
OEP_CONFIG = "ros2/configs/oep_yolov8_benchmark.toml"
DEVICE_LIST_PROGRAM = PROJECT_ROOT / "cpp/build-openvino/list_openvino_devices"
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")

DETECTORS = {
    "none": {
        "description": "R0: no detector, the monitor receives the published frames",
        "result_topic": "/camera/image_raw",
    },
    "oep": {
        "description": "Robotics AI Suite OpenVINO YOLOv8 node (ros-jazzy-openvino-yolov8)",
        "result_topic": "/pipeline1/camera/image_raw/yolo_frame",
    },
    "ours": {
        "description": "This repository's OpenVINO detector as a ROS 2 node",
        "result_topic": "/person_detector/detections",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--detector", choices=DETECTORS, required=True)
    parser.add_argument("--rate", type=float, default=30.0,
                        help="Frames per second to publish; 0 publishes as fast as possible")
    parser.add_argument("--video", default=DEFAULT_VIDEO)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--cooldown", type=int, default=30,
                        help="Last frames excluded from timing (end-of-stream effects)")
    parser.add_argument("--queue-depth", type=int, default=10)
    parser.add_argument("--output", help="Result JSON (default: under results/yolo11n/ros2/)")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def cpu_seconds(pid: int) -> float:
    """User + system CPU time of a running process."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / CLOCK_TICKS


def wait_for_line(process: subprocess.Popen, text: str, timeout_s: float) -> None:
    """Read the process output until a line contains text."""
    deadline = time.monotonic() + timeout_s
    for line in process.stdout:
        if text in line:
            return
        if time.monotonic() > deadline:
            break
    raise SystemExit(f"Did not see '{text}' within {timeout_s:.0f} s")


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_detector(args: argparse.Namespace, log_path: Path) -> subprocess.Popen | None:
    if args.detector == "none":
        return None
    if args.detector == "oep":
        command = [OEP_NODE, "--toml", OEP_CONFIG]
    else:
        command = [f"{PACKAGE_LIB}/person_detector", "--ros-args",
                   "-p", f"model:={args.model}", "-p", "device:=GPU"]
    log = log_path.open("w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True)
    return process


def wait_for_subscriber(topic: str, timeout_s: float = 120.0) -> None:
    """Wait until the detector subscribes to the input topic (its model is compiled)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        info = subprocess.run(["ros2", "topic", "info", topic], capture_output=True,
                              text=True, check=False).stdout
        if "Subscription count: 0" not in info and "Subscription count" in info:
            return
        time.sleep(1.0)
    raise SystemExit(f"No subscriber on {topic} after {timeout_s:.0f} s")


def prime(args: argparse.Namespace) -> None:
    """Send 30 untimed frames through the detector before the timed runs.

    The OEP node creates its result publisher only when its first result is
    ready, so the monitor can subscribe only after that. Priming also warms up
    the iGPU.
    """
    subprocess.run(
        [f"{PACKAGE_LIB}/video_publisher", "--ros-args", "-p", f"video:={args.video}",
         "-p", "rate:=30.0", "-p", "max_frames:=30", "-p", "min_subscribers:=1",
         "-p", "linger_s:=1.0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)


def timed_run(args: argparse.Namespace, detector: subprocess.Popen | None, index: int) -> dict:
    work = Path(WORK_DIR)
    record_path = work / f"run{index}_publisher.json"
    monitor_path = work / f"run{index}_monitor.json"
    for path in (record_path, monitor_path):
        path.unlink(missing_ok=True)
    result_topic = DETECTORS[args.detector]["result_topic"]

    monitor = subprocess.Popen(
        [f"{PACKAGE_LIB}/latency_monitor", "--ros-args",
         "-p", f"topic:={result_topic}", "-p", f"output:={monitor_path}",
         "-p", f"queue_depth:={args.queue_depth}", "-p", "idle_timeout_s:=3.0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    publisher_command = [
        f"{PACKAGE_LIB}/video_publisher", "--ros-args",
        "-p", f"video:={args.video}", "-p", f"rate:={args.rate}",
        "-p", f"warmup_frames:={args.warmup}", "-p", f"queue_depth:={args.queue_depth}",
        "-p", "min_subscribers:=1", "-p", f"record:={record_path}"]

    if args.detector == "none":
        # The monitor subscribes to the frames themselves, once the publisher exists.
        publisher = subprocess.Popen(publisher_command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        wait_for_line(monitor, "Subscribed", 60)
    else:
        wait_for_line(monitor, "Subscribed", 60)
        time.sleep(1.0)  # let the monitor match the detector's result publisher
        publisher = subprocess.Popen(publisher_command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)

    detector_cpu_start = cpu_seconds(detector.pid) if detector else 0.0
    wall_start = time.monotonic()
    _, _, publisher_usage = os.wait4(publisher.pid, 0)
    publisher.returncode = 0
    wall = time.monotonic() - wall_start
    detector_cpu = (cpu_seconds(detector.pid) - detector_cpu_start) if detector else 0.0
    monitor.stdout.read()  # drain until the monitor exits after its idle timeout
    _, _, monitor_usage = os.wait4(monitor.pid, 0)
    monitor.returncode = 0

    record = json.loads(record_path.read_text())
    received = json.loads(monitor_path.read_text())
    arrivals = dict(zip(received["stamps_ns"], received["received_ns"]))
    stamps = record["stamps_ns"]
    timed = stamps[args.warmup:len(stamps) - args.cooldown]
    latencies = [(arrivals[stamp] - stamp) / 1e6 for stamp in timed if stamp in arrivals]
    last_arrival = max(arrivals[stamp] for stamp in timed if stamp in arrivals)
    elapsed = (last_arrival - timed[0]) / 1e9

    def cores(usage) -> float:
        return (usage.ru_utime + usage.ru_stime) / wall

    return {
        "frames_published": record["frames_published"],
        "frames_timed": len(timed),
        "results_timed": len(latencies),
        "missed_frames": len(timed) - len(latencies),
        "fps": len(latencies) / elapsed,
        "latencies_ms": latencies,
        "message_bytes": received["message_bytes"],
        "result_type": received["type"],
        "reliable": received["reliable"],
        "decode_ms_mean": record["decode_ms_mean"],
        "cpu_cores_used": {
            "detector": detector_cpu / wall,
            "publisher": cores(publisher_usage),
            "monitor": cores(monitor_usage),
        },
    }


def percentile(values: list, fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def device_name(device: str) -> str | None:
    if not DEVICE_LIST_PROGRAM.is_file():
        return None
    output = subprocess.run([str(DEVICE_LIST_PROGRAM)], capture_output=True, text=True,
                            timeout=60, check=False).stdout
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(f"- {device}:"):
            return line.split(":", 1)[1].strip()
    return None


def default_output(args: argparse.Namespace) -> Path:
    rate = "max" if args.rate <= 0 else f"{args.rate:g}fps"
    name = f"{Path(args.video).stem}_ros2_{args.detector}_{rate}"
    suffix = "" if args.detector == "none" else "_openvino_gpu"
    return Path(RESULTS_DIR) / f"{name}{suffix}.json"


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    for path in (args.video, f"{PACKAGE_LIB}/video_publisher", f"{PACKAGE_LIB}/latency_monitor"):
        if not Path(path).is_file():
            raise SystemExit(f"File not found: {path} (build ros2/ with colcon first)")
    if "ROS_DISTRO" not in os.environ:
        raise SystemExit("Source /opt/ros/jazzy/setup.bash and ros2/install/setup.bash first.")
    Path(WORK_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Detector: {DETECTORS[args.detector]['description']}")
    print(f"Video: {args.video}, rate: {'max' if args.rate <= 0 else args.rate}")
    detector = start_detector(args, Path(WORK_DIR) / f"detector_{args.detector}.log")
    runs = []
    try:
        if detector:
            wait_for_subscriber("/camera/image_raw")
            prime(args)
            print("Detector ready (primed with 30 frames)")
        for index in range(args.runs):
            run = timed_run(args, detector, index)
            runs.append(run)
            cpu = run["cpu_cores_used"]
            print(f"Run {index + 1}/{args.runs}: {run['fps']:.2f} fps, "
                  f"latency mean {statistics.mean(run['latencies_ms']):.2f} ms, "
                  f"{run['missed_frames']} missed of {run['frames_timed']}, "
                  f"CPU detector {cpu['detector']:.2f} / publisher {cpu['publisher']:.2f} / "
                  f"monitor {cpu['monitor']:.2f} cores")
            time.sleep(1.0)
    finally:
        stop(detector)

    latencies = [value for run in runs for value in run["latencies_ms"]]
    fps_values = [run["fps"] for run in runs]
    print(f"Throughput: {statistics.mean(fps_values):.2f} fps "
          f"(min {min(fps_values):.2f}, max {max(fps_values):.2f})")
    print(f"Latency: mean {statistics.mean(latencies):.2f} ms, "
          f"p50 {percentile(latencies, 0.50):.2f} ms, p95 {percentile(latencies, 0.95):.2f} ms, "
          f"max {max(latencies):.2f} ms")
    print(f"Missed frames: {[run['missed_frames'] for run in runs]}")

    first = runs[0]
    report = {
        "pipeline": {
            "name": f"ros2_{args.detector}",
            "description": DETECTORS[args.detector]["description"],
            "input_topic": "/camera/image_raw",
            "result_topic": DETECTORS[args.detector]["result_topic"],
            "result_type": first["result_type"],
            "result_message_bytes": first["message_bytes"],
            "reliable": first["reliable"],
            "queue_depth": args.queue_depth,
            "publish_rate": args.rate if args.rate > 0 else "max",
            **({"config": OEP_CONFIG} if args.detector == "oep" else {}),
        },
        "video": {"path": args.video, "frames": first["frames_published"]},
        "model": {"path": args.model} if args.detector != "none" else None,
        "device": {
            "openvino_device": "GPU" if args.detector != "none" else None,
            "name": device_name("GPU") if args.detector != "none" else None,
            "logical_cpu_cores": os.cpu_count(),
        },
        "runs": {
            "count": args.runs,
            "warmup_frames_excluded": args.warmup,
            "cooldown_frames_excluded": args.cooldown,
            "fps": fps_values,
            "missed_frames": [run["missed_frames"] for run in runs],
            "cpu_cores_used": [run["cpu_cores_used"] for run in runs],
            "decode_ms_mean": [run["decode_ms_mean"] for run in runs],
        },
        "summary": {
            "mean_fps": statistics.mean(fps_values),
            "mean_missed_frames": statistics.mean(run["missed_frames"] for run in runs),
            "mean_cpu_cores_used": {
                name: statistics.mean(run["cpu_cores_used"][name] for run in runs)
                for name in ("detector", "publisher", "monitor")
            },
        },
        "latency": {
            "definition": "result arrival minus header.stamp (set right after decoding)",
            "mean_ms": statistics.mean(latencies),
            "p50_ms": percentile(latencies, 0.50),
            "p95_ms": percentile(latencies, 0.95),
            "max_ms": max(latencies),
        },
        "environment": {
            "ros_distro": os.environ.get("ROS_DISTRO"),
            "rmw": os.environ.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp (default)"),
            "python": sys.version.split()[0],
        },
    }
    if not args.no_save:
        output = Path(args.output) if args.output else default_output(args)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
