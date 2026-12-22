"""Prepare the MOT17-04 video benchmark.

1. Fetch only MOT17-04-FRCNN (JPEG frames, gt/, seqinfo.ini) from the official
   MOT17.zip with HTTP range requests, instead of downloading all 5.86 GB.
2. Encode the frames into H.264 MP4 files at 1080p (native), 720p and 480p with
   identical codec settings, so resolution is the only difference.

Source: https://motchallenge.net/data/MOT17/ (CC BY-NC-SA 3.0).
MOT17 ships each sequence three times (DPM, FRCNN, SDP) with identical frames;
only the FRCNN copy is fetched.

Requirements: ffmpeg/ffprobe on PATH and the remotezip package:

    .venv/bin/python -m pip install remotezip
    .venv/bin/python scripts/prepare_video_mot17.py
"""

import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from pathlib import Path

from remotezip import RemoteZip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOT17_URL = "https://motchallenge.net/data/MOT17.zip"
SEQUENCE = "MOT17-04-FRCNN"
ARCHIVE_PREFIX = f"MOT17/train/{SEQUENCE}/"
KEPT_ENTRIES = ("img1/", "gt/", "seqinfo.ini")
VIDEO_DIRECTORY = PROJECT_ROOT / "datasets/videos/mot17"
SEQUENCE_DIRECTORY = VIDEO_DIRECTORY / SEQUENCE
DOWNLOAD_WORKERS = 8
# Output name -> ffmpeg scale filter (None keeps the native 1920x1080).
RESOLUTIONS = {
    "MOT17-04_1080p.mp4": None,
    "MOT17-04_720p.mp4": "scale=1280:720:flags=bicubic",
    "MOT17-04_480p.mp4": "scale=854:480:flags=bicubic",
}


def fetch_sequence() -> None:
    """Download the sequence files, skipping files that are already complete."""
    with RemoteZip(MOT17_URL) as archive:
        members = [
            info
            for info in archive.infolist()
            if info.filename.startswith(ARCHIVE_PREFIX)
            and not info.is_dir()
            and info.filename[len(ARCHIVE_PREFIX):].startswith(KEPT_ENTRIES)
        ]

    def target_of(info) -> Path:
        return SEQUENCE_DIRECTORY / info.filename[len(ARCHIVE_PREFIX):]

    pending = [
        info.filename
        for info in members
        if not (
            target_of(info).is_file()
            and target_of(info).stat().st_size == info.file_size
        )
    ]
    print(
        f"{SEQUENCE}: {len(members)} files, "
        f"{len(members) - len(pending)} already downloaded"
    )

    # One request per small file is latency-bound, so each worker thread
    # keeps its own range-request connection.
    local = threading.local()
    lock = threading.Lock()
    completed = 0

    def fetch(name: str) -> None:
        nonlocal completed
        if not hasattr(local, "archive"):
            local.archive = RemoteZip(MOT17_URL)
        info = local.archive.getinfo(name)
        target = target_of(info)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        partial.write_bytes(local.archive.read(info))
        partial.replace(target)
        with lock:
            completed += 1
            if completed % 100 == 0 or completed == len(pending):
                print(f"  downloaded {completed}/{len(pending)}")

    with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
        list(pool.map(fetch, pending))

    mismatched = [
        info.filename
        for info in members
        if target_of(info).stat().st_size != info.file_size
    ]
    if mismatched:
        raise SystemExit(f"Size mismatch in {len(mismatched)} files.")


def read_sequence_info() -> tuple[int, int]:
    parser = ConfigParser()
    parser.read(SEQUENCE_DIRECTORY / "seqinfo.ini")
    frame_rate = parser.getint("Sequence", "frameRate")
    frame_count = parser.getint("Sequence", "seqLength")
    frames_on_disk = len(list((SEQUENCE_DIRECTORY / "img1").glob("*.jpg")))
    if frames_on_disk != frame_count:
        raise SystemExit(
            f"Expected {frame_count} frames, found {frames_on_disk}."
        )
    return frame_rate, frame_count


def encode_videos(frame_rate: int) -> None:
    for output_name, scale_filter in RESOLUTIONS.items():
        output_path = VIDEO_DIRECTORY / output_name
        if output_path.is_file():
            print(f"Already encoded: {output_name}")
            continue
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(frame_rate),
            "-i", str(SEQUENCE_DIRECTORY / "img1/%06d.jpg"),
        ]
        if scale_filter:
            command += ["-vf", scale_filter]
        command += [
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-g", str(frame_rate), "-bf", "2", "-pix_fmt", "yuv420p",
            "-an", "-movflags", "+faststart", str(output_path),
        ]
        print(f"Encoding {output_name}...")
        subprocess.run(command, check=True)


def describe_videos(frame_count: int) -> None:
    for output_name in RESOLUTIONS:
        output_path = VIDEO_DIRECTORY / output_name
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-count_packets", "-show_entries",
                "stream=width,height,avg_frame_rate,nb_read_packets",
                "-of", "csv=p=0", str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        width, height, frame_rate, packets = probe.stdout.strip().split(",")
        if int(packets) != frame_count:
            raise SystemExit(f"{output_name}: {packets} frames, expected {frame_count}.")
        size_mb = output_path.stat().st_size / 1e6
        print(
            f"  {output_name:20s} {width}x{height} {frame_rate} fps "
            f"{packets} frames {size_mb:.1f} MB"
        )


def main() -> None:
    fetch_sequence()
    frame_rate, frame_count = read_sequence_info()
    encode_videos(frame_rate)
    print(f"MOT17-04 videos ready: {VIDEO_DIRECTORY}")
    describe_videos(frame_count)


if __name__ == "__main__":
    main()
