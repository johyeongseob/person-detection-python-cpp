"""Benchmark DL Streamer gvadetect on a video (pipeline D).

Pipeline D replaces the C++ detector of pipelines A-C with DL Streamer's
gvadetect element. gvadetect does preprocessing, OpenVINO inference and YOLO11
post-processing itself, using the model_info that
scripts/prepare_yolo11n_openvino.py stores in the IR. The decoder front end is
the same as in the C++ GStreamer pipeline (filesrc to queue). This script only
starts the pipeline and measures it, the same way gst-launch-1.0 would run it.

DL Streamer ships its own GStreamer, so run this with the system Python inside
the DL Streamer environment:

    source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
    python3 scripts/benchmark_video_dlstreamer.py \
        datasets/videos/mot17/MOT17-04_1080p.mp4 --hint THROUGHPUT

Measurement matches detect_person_video_openvino:
- Each run builds the pipeline, plays the whole video into fakesink, and
  excludes the first --warmup frames from timing (model compilation and
  first-inference cost).
- Throughput is timed frames divided by wall time, and CPU cores used is
  process CPU time divided by wall time over the same frames.
- Frame latency runs from the frame entering gvadetect until it leaves the
  pipeline with its detections.
- Detections are counted in one extra, untimed run that writes metadata with
  gvametapublish, so writing results does not slow the timed runs.
  gvadetect has no option to keep one class, so it post-processes all 80 COCO
  classes, and only "person" detections are reported.

The video may also be an rtsp:// URL, as with detect_person_video_openvino:
rtspsrc and rtph264depay replace filesrc and qtdemux, and --frames N stops each
run after N frames, since a live stream has no end. For a stream the result also
has the latency from a frame's arrival until its detections leave the pipeline,
and the frames missing from the stream (gaps in the timestamps):

    bash scripts/stream_rtsp.sh 1080p    # in another terminal, with MediaMTX
    python3 scripts/benchmark_video_dlstreamer.py \
        rtsp://127.0.0.1:8554/MOT17-04_1080p --frames 1050 --hint THROUGHPUT
"""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "models/yolo11n/openvino/yolo11n.xml"
RESULTS_DIR = "results/yolo11n/video"
OPENVINO_VERSION_FILE = Path("/opt/intel/openvino/runtime/version.txt")
DEVICE_LIST_PROGRAM = PROJECT_ROOT / "cpp/build-openvino/list_openvino_devices"

# Same thresholds as the C++ detectors. NMS IoU (0.7) comes from the IR.
CONFIDENCE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.7
INPUT_SIZE = 640

FILE_WARMUP_FRAMES = 10
# gvadetect compiles the model when the pipeline starts. A file simply waits,
# but a live stream keeps sending, so frames that arrive meanwhile (about 1.2 s
# on the iGPU) queue up and are then processed in a burst. Skipping the first
# 3 s keeps that start-up backlog out of the throughput and latency figures.
STREAM_WARMUP_FRAMES = 90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", help="input video, e.g. datasets/videos/mot17/MOT17-04_1080p.mp4, "
                                      "or an rtsp:// URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenVINO IR with model_info")
    parser.add_argument("--device", default="GPU", help="OpenVINO device for gvadetect")
    parser.add_argument("--nireq", type=int, default=0,
                        help="gvadetect infer requests; 0 lets DL Streamer choose (default)")
    parser.add_argument("--hint", choices=["LATENCY", "THROUGHPUT"],
                        help="OpenVINO performance hint; DL Streamer's default is LATENCY")
    parser.add_argument("--backend", help="gvadetect pre-process-backend, e.g. opencv or ie")
    parser.add_argument("--runs", type=int, default=3, help="timed runs (default 3)")
    parser.add_argument("--warmup", type=int,
                        help="frames excluded from timing at the start of each run "
                             f"(default {FILE_WARMUP_FRAMES}, or {STREAM_WARMUP_FRAMES} "
                             "for an rtsp:// URL)")
    parser.add_argument("--frames", type=int, default=0,
                        help="frames per run, warm-up included; 0 plays the whole video. "
                             "Required for an rtsp:// URL")
    parser.add_argument("--no-count", action="store_true",
                        help="skip the extra run that counts detections, e.g. when "
                             "several streams are measured at once")
    parser.add_argument("--output", help="result JSON path")
    parser.add_argument("--no-save", action="store_true", help="do not write the result JSON")
    args = parser.parse_args()
    if args.warmup is None:
        args.warmup = STREAM_WARMUP_FRAMES if is_rtsp(args.video) else FILE_WARMUP_FRAMES
    if args.nireq < 0 or args.runs < 1 or args.warmup < 0 or args.frames < 0:
        parser.error("--nireq, --warmup and --frames must be >= 0 and --runs >= 1")
    if is_rtsp(args.video) and args.frames <= args.warmup:
        parser.error("an rtsp:// URL needs --frames larger than --warmup")
    return args


def is_rtsp(video: str) -> bool:
    return video.startswith("rtsp://")


def detect_element(args: argparse.Namespace) -> str:
    properties = [
        f"model={args.model}",
        f"device={args.device}",
        f"threshold={CONFIDENCE_THRESHOLD}",
    ]
    if args.nireq:
        properties.append(f"nireq={args.nireq}")
    if args.hint:
        properties.append(f"ie-config=PERFORMANCE_HINT={args.hint}")
    if args.backend:
        properties.append(f"pre-process-backend={args.backend}")
    return "gvadetect name=detect " + " ".join(properties)


def pipeline_description(args: argparse.Namespace, sink: str) -> str:
    # Same front end as detect_person_video_openvino: RTSP over TCP, starting
    # at a keyframe, so no partly decoded frames reach the detector.
    if is_rtsp(args.video):
        source = (f'rtspsrc location="{args.video}" protocols=tcp ! '
                  "rtph264depay wait-for-keyframe=true")
    else:
        source = f'filesrc location="{args.video}" ! qtdemux'
    return (
        f"{source} ! h264parse ! avdec_h264 ! "
        "queue max-size-buffers=4 ! videoconvert ! "
        f"{detect_element(args)} ! {sink}"
    )


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def run_pipeline(description: str, on_frame_in=None, on_frame_out=None,
                 stop_after: int = 0) -> Gst.Caps:
    """Play a pipeline to the end and return the caps that reached gvadetect.

    stop_after > 0 sends end-of-stream once that many frames have left the
    pipeline; a live stream never ends on its own. Frames still in flight may
    reach the sink after that, so callers ignore frames past stop_after.
    """
    pipeline = Gst.parse_launch(description)
    detect_pad = pipeline.get_by_name("detect").get_static_pad("sink")
    sink_pad = pipeline.get_by_name("sink").get_static_pad("sink")
    if on_frame_in:
        detect_pad.add_probe(Gst.PadProbeType.BUFFER,
                             lambda pad, info: on_frame_in(info.get_buffer()) or Gst.PadProbeReturn.OK)
    if on_frame_out:
        sink_pad.add_probe(Gst.PadProbeType.BUFFER,
                           lambda pad, info: on_frame_out(pad, info.get_buffer())
                           or Gst.PadProbeReturn.OK)
    if stop_after:
        left = {"frames": 0}

        def count(pad, info):
            left["frames"] += 1
            if left["frames"] == stop_after:
                # Ask the main thread to stop; sending EOS from a streaming
                # thread could deadlock.
                pipeline.post_message(Gst.Message.new_application(
                    pipeline, Gst.Structure.new_empty("stop")))
            return Gst.PadProbeReturn.OK

        sink_pad.add_probe(Gst.PadProbeType.BUFFER, count)

    pipeline.set_state(Gst.State.PLAYING)
    bus = pipeline.get_bus()
    while True:
        message = bus.timed_pop_filtered(
            Gst.CLOCK_TIME_NONE,
            Gst.MessageType.EOS | Gst.MessageType.ERROR | Gst.MessageType.APPLICATION,
        )
        if message.type != Gst.MessageType.APPLICATION:
            break
        pipeline.send_event(Gst.Event.new_eos())
    caps = detect_pad.get_current_caps()
    pipeline.set_state(Gst.State.NULL)
    if message.type == Gst.MessageType.ERROR:
        error, debug = message.parse_error()
        raise SystemExit(f"GStreamer error: {error.message}\n{debug}")
    return caps


def arrival_delay_ms(pad, buffer) -> float | None:
    """How long ago a live frame reached the receiver, in milliseconds.

    rtspsrc stamps each frame with the pipeline running time at which its
    packets arrived, so the running time now minus that stamp covers
    depayloading, decoding, queues, gvadetect and everything up to this pad.
    """
    element = pad.get_parent_element()
    clock = element.get_clock()
    event = pad.get_sticky_event(Gst.EventType.SEGMENT, 0)
    if clock is None or event is None or buffer.pts == Gst.CLOCK_TIME_NONE:
        return None
    running = event.parse_segment().to_running_time(Gst.Format.TIME, buffer.pts)
    if running == Gst.CLOCK_TIME_NONE:
        return None
    now = clock.get_time() - element.get_base_time()
    return (now - running) / 1e6


def timed_run(args: argparse.Namespace) -> dict:
    entered = {}
    latencies_ms = []
    arrival_ms = []
    live = is_rtsp(args.video)
    state = {"frames": 0, "missed": 0, "previous_pts": None, "frame_ns": None}

    def frame_in(buffer):
        entered[buffer.pts] = time.perf_counter()

    def frame_out(pad, buffer):
        now = time.perf_counter()
        if args.frames and state["frames"] >= args.frames:
            return  # in flight when the run was stopped
        state["frames"] += 1
        start = entered.pop(buffer.pts, None)
        if live:
            track_stream(pad, buffer)
        if state["frames"] == args.warmup:
            state["start"], state["cpu_start"] = now, cpu_seconds()
        elif state["frames"] > args.warmup:
            if start is not None:
                latencies_ms.append((now - start) * 1000.0)
            if live:
                delay = arrival_delay_ms(pad, buffer)
                if delay is not None:
                    arrival_ms.append(delay)
            state["end"], state["cpu_end"] = now, cpu_seconds()

    def track_stream(pad, buffer):
        # A gap of more than 1.5 frame intervals between timestamps means
        # frames were lost or dropped on the way, as in the C++ benchmark.
        if state["frame_ns"] is None:
            caps = pad.get_current_caps()
            ok, num, den = caps.get_structure(0).get_fraction("framerate") if caps else (False, 0, 0)
            if ok and num > 0:
                state["frame_ns"] = Gst.SECOND * den / num
        previous = state["previous_pts"]
        if previous is not None and state["frame_ns"] and buffer.pts > previous:
            interval = (buffer.pts - previous) / state["frame_ns"]
            if interval > 1.5:
                state["missed"] += round(interval) - 1
        state["previous_pts"] = buffer.pts

    if args.warmup == 0:
        state["start"], state["cpu_start"] = time.perf_counter(), cpu_seconds()
    caps = run_pipeline(pipeline_description(args, "fakesink name=sink sync=false"),
                        frame_in, frame_out, args.frames)
    timed_frames = state["frames"] - args.warmup
    if timed_frames <= 0 or "end" not in state:
        raise SystemExit(f"The video has fewer than {args.warmup + 1} frames.")
    wall = state["end"] - state["start"]
    return {
        "frames": state["frames"],
        "fps": timed_frames / wall,
        "wall_seconds": wall,
        "cpu_cores_used": (state["cpu_end"] - state["cpu_start"]) / wall,
        "latencies_ms": latencies_ms,
        "arrival_latencies_ms": arrival_ms,
        "missed_frames": state["missed"],
        "caps": caps,
    }


def count_detections(args: argparse.Namespace) -> dict:
    """Run once with gvametapublish and count detections per class."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "detections.jsonl"
        sink = (
            "gvametaconvert format=json ! "
            f"gvametapublish method=file file-format=json-lines file-path={path} ! "
            "fakesink name=sink sync=false"
        )
        run_pipeline(pipeline_description(args, sink), stop_after=args.frames)
        frames = persons = all_classes = 0
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            if args.frames and frames == args.frames:
                break  # in flight when the run was stopped
            frames += 1
            for item in json.loads(line).get("objects", []):
                all_classes += 1
                persons += item.get("detection", {}).get("label") == "person"
    return {"frames": frames, "persons": persons, "all_classes": all_classes}


def percentile(values: list, fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def device_name(device: str) -> str | None:
    """Read the device name with the C++ device-list program, if it is built."""
    if not DEVICE_LIST_PROGRAM.is_file():
        return None
    try:
        output = subprocess.run([str(DEVICE_LIST_PROGRAM)], capture_output=True,
                                text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(f"- {device}:"):
            return line.split(":", 1)[1].strip()
    return None


def default_output(args: argparse.Namespace) -> Path:
    # An RTSP URL is named after its stream path, e.g. rtsp_MOT17-04_1080p_...
    video = "rtsp_" + args.video.rstrip("/").rsplit("/", 1)[-1] if is_rtsp(args.video) \
        else Path(args.video).stem
    name = video + "_dlstreamer"
    if args.nireq:
        name += f"_nireq{args.nireq}"
    if args.hint:
        name += f"_{args.hint.lower()}"
    if args.backend:
        name += f"_{args.backend.replace('-', '_')}"
    return Path(RESULTS_DIR) / f"{name}_openvino_{args.device.lower()}.json"


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    live = is_rtsp(args.video)
    for path in ([] if live else [args.video]) + [args.model]:
        if not Path(path).is_file():
            raise SystemExit(f"File not found: {path}")
    Gst.init(None)
    if Gst.ElementFactory.find("gvadetect") is None:
        raise SystemExit("gvadetect not found. Run: "
                         "source /opt/intel/dlstreamer/scripts/setup_dls_env.sh")

    print(f"Pipeline: {pipeline_description(args, 'fakesink sync=false')}")
    runs = []
    for index in range(args.runs):
        result = timed_run(args)
        runs.append(result)
        print(f"Run {index + 1}/{args.runs}: {result['fps']:.2f} fps, "
              f"{result['frames']} frames, CPU {result['cpu_cores_used']:.2f} cores"
              + (f", {result['missed_frames']} missed frames" if live else ""))
    frames = runs[0]["frames"]
    detections = None
    if not args.no_count:
        detections = count_detections(args)
        if detections["frames"] != frames:
            raise SystemExit(f"Count run saw {detections['frames']} frames, expected {frames}.")

    structure = runs[0]["caps"].get_structure(0)
    _, fps_num, fps_den = structure.get_fraction("framerate")
    latencies = [value for run in runs for value in run["latencies_ms"]]
    fps_values = [run["fps"] for run in runs]
    cores = [run["cpu_cores_used"] for run in runs]
    plugin = Gst.Registry.get().find_plugin("videoanalytics")

    print(f"Throughput: {statistics.mean(fps_values):.2f} fps "
          f"(min {min(fps_values):.2f}, max {max(fps_values):.2f})")
    print(f"CPU cores used: {statistics.mean(cores):.2f}")
    print(f"Frame latency: mean {statistics.mean(latencies):.2f} ms, "
          f"p95 {percentile(latencies, 0.95):.2f} ms")
    if detections:
        print(f"Detections: {detections['persons']} persons "
              f"({detections['all_classes']} in all classes)")
    arrival = [value for run in runs for value in run["arrival_latencies_ms"]]
    if arrival:
        print(f"Latency from a frame's arrival to its detections: mean "
              f"{statistics.mean(arrival):.2f} ms, p50 {percentile(arrival, 0.50):.2f} ms, "
              f"p95 {percentile(arrival, 0.95):.2f} ms, max {max(arrival):.2f} ms")

    hint = args.hint or "LATENCY (DL Streamer default)"
    stage_times = {
        "frame_total": {
            "mean_ms": statistics.mean(latencies),
            "p50_ms": percentile(latencies, 0.50),
            "p95_ms": percentile(latencies, 0.95),
        },
    }
    if arrival:
        stage_times["latency"] = {
            "mean_ms": statistics.mean(arrival),
            "p50_ms": percentile(arrival, 0.50),
            "p95_ms": percentile(arrival, 0.95),
            "max_ms": max(arrival),
        }
    report = {
        "pipeline": {
            "name": "dlstreamer",
            "infer_requests": args.nireq or "DL Streamer default",
            "asynchronous": True,
            "performance_mode": hint,
            "pre_process_backend": args.backend or "DL Streamer default",
            "description": ("RTSP input, " if live else "")
            + "Stage D: GStreamer (avdec_h264 + queue) + DL Streamer gvadetect",
            "decoder": pipeline_description(args, "fakesink sync=false"),
            "input_format": structure.get_string("format"),
        },
        "video": {
            "path": args.video,
            "width": structure.get_int("width")[1],
            "height": structure.get_int("height")[1],
            "fps": fps_num / fps_den,
            "frames": frames,
        },
        "model": {
            "path": args.model,
            "input_size": INPUT_SIZE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "nms_iou_threshold": NMS_IOU_THRESHOLD,
        },
        "device": {
            "openvino_device": args.device,
            "name": device_name(args.device),
            "logical_cpu_cores": os.cpu_count(),
        },
        "runs": {
            "count": args.runs,
            "warmup_frames_excluded": args.warmup,
            "fps": fps_values,
            "wall_seconds": [run["wall_seconds"] for run in runs],
            "cpu_cores_used": cores,
            **({"missed_frames": [run["missed_frames"] for run in runs]} if live else {}),
        },
        "detections": {
            "persons": detections["persons"],
            "all_classes": detections["all_classes"],
            "counted_in": "one extra untimed run with gvametapublish",
        } if detections else None,
        "summary": {
            "mean_fps": statistics.mean(fps_values),
            "mean_cpu_cores_used": statistics.mean(cores),
            "persons_per_frame": detections["persons"] / frames if detections else None,
        },
        "stage_times": stage_times,
        "environment": {
            "openvino": (OPENVINO_VERSION_FILE.read_text().splitlines()[0]
                         if OPENVINO_VERSION_FILE.is_file() else None),
            "dlstreamer": plugin.get_version() if plugin else None,
            "gstreamer": Gst.version_string(),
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
