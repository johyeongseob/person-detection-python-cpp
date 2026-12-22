#!/usr/bin/env bash
# Put the files the browser demo loads into browser-demo/assets/:
# the YOLO11n ONNX model and the four Intel sample videos.
#
# Creates the model and downloads the videos first when they are missing.
# With --site DIR, also copies the deployable page (without the C++
# comparison tool) and its assets into DIR, as published to GitHub Pages.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
demo_dir="${project_root}/browser-demo"
asset_dir="${demo_dir}/assets"
model="${project_root}/models/yolo11n/yolo11n.onnx"
video_dir="${project_root}/datasets/videos/intel_sample_videos"
videos=(
    classroom.mp4
    worker-zone-detection.mp4
    people-detection.mp4
    person-bicycle-car-detection.mp4
)
page_files=(index.html app.js detector.js style.css)

site_dir=""
if [[ $# -gt 0 ]]; then
    if [[ $# -ne 2 || "$1" != "--site" ]]; then
        echo "Usage: $0 [--site DIR]" >&2
        exit 2
    fi
    site_dir="$2"
fi

if [[ ! -s "${model}" ]]; then
    bash "${script_dir}/prepare_yolo11n.sh"
fi
bash "${script_dir}/prepare_video_samples.sh"

mkdir -p "${asset_dir}/videos"
cp "${model}" "${asset_dir}/yolo11n.onnx"
for video in "${videos[@]}"; do
    cp "${video_dir}/${video}" "${asset_dir}/videos/${video}"
done
echo "Browser demo assets ready: ${asset_dir}"

if [[ -n "${site_dir}" ]]; then
    mkdir -p "${site_dir}"
    for file in "${page_files[@]}"; do
        cp "${demo_dir}/${file}" "${site_dir}/${file}"
    done
    rm -rf "${site_dir}/assets"
    cp -r "${asset_dir}" "${site_dir}/assets"
    echo "Browser demo site ready: ${site_dir}"
fi
