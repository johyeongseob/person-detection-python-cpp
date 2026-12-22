#!/usr/bin/env bash
# Download the Intel sample videos used for the video demo.
# Source: https://github.com/intel-iot-devkit/sample-videos (CC BY 4.0)
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
video_dir="${project_root}/datasets/videos/intel_sample_videos"
base_url="https://github.com/intel-iot-devkit/sample-videos/raw/master"
videos=(
    people-detection.mp4
    classroom.mp4
    worker-zone-detection.mp4
    person-bicycle-car-detection.mp4
)

mkdir -p "${video_dir}"
for video in "${videos[@]}"; do
    if [[ -s "${video_dir}/${video}" ]]; then
        echo "Already available: ${video}"
        continue
    fi
    echo "Downloading ${video}..."
    curl -fL --retry 3 -o "${video_dir}/${video}.part" "${base_url}/${video}"
    mv "${video_dir}/${video}.part" "${video_dir}/${video}"
done

echo "Sample videos ready: ${video_dir}"
