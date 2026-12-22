#!/usr/bin/env bash
# Stream a recorded MOT17-04 video over RTSP, looped at its real frame rate
# (30 fps), so the video pipelines can read it the way they would read a camera.
#
# Needs MediaMTX (https://github.com/bluenviron/mediamtx) running on this
# machine. It listens for RTSP on port 8554 by default. ffmpeg sends the H.264
# stream unchanged (-c copy), so the frames match the file used in the
# file-input benchmark.
#
# Usage: bash scripts/stream_rtsp.sh [480p|720p|1080p] [path]
#   Publishes rtsp://127.0.0.1:8554/<path>. Defaults: 1080p, path named after
#   the file (e.g. MOT17-04_1080p), so result files carry the resolution.
#   Stop with Ctrl+C.
set -euo pipefail

resolution="${1:-1080p}"
stream_path="${2:-MOT17-04_${resolution}}"
rtsp_port=8554

case "${resolution}" in
    480p | 720p | 1080p) ;;
    *)
        echo "Usage: bash scripts/stream_rtsp.sh [480p|720p|1080p] [path]" >&2
        exit 2
        ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
video="${project_root}/datasets/videos/mot17/MOT17-04_${resolution}.mp4"

if [[ ! -s "${video}" ]]; then
    echo "Missing ${video}" >&2
    echo "Create it with: .venv/bin/python scripts/prepare_video_mot17.py" >&2
    exit 1
fi

if ! (exec 3<>"/dev/tcp/127.0.0.1/${rtsp_port}") 2>/dev/null; then
    echo "No RTSP server on port ${rtsp_port}. Start MediaMTX first." >&2
    exit 1
fi

url="rtsp://127.0.0.1:${rtsp_port}/${stream_path}"
echo "Streaming ${video##*/} (looped, real time) to ${url}"
exec ffmpeg -hide_banner -loglevel warning \
    -re -stream_loop -1 -i "${video}" \
    -c copy -f rtsp -rtsp_transport tcp "${url}"
