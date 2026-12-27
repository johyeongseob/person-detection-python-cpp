#!/usr/bin/env bash
# Put the files the browser demo loads into browser-demo/assets/:
# the YOLO11n ONNX model, the four Intel sample videos, and the ONNX Runtime
# Web files, so the page loads nothing from other sites.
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

# ONNX Runtime Web from the npm registry. The SHA-512 is the registry's
# published integrity value for this version; the build stops if the
# download differs.
ort_version="1.31.1"
ort_url="https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-${ort_version}.tgz"
ort_sha512="e46787f9b590f87c4cd74cfb7ab1a5b16aabcabc0c6d2be6ff5b6422c2934f8f20d1f235f555d5542e37e6de2ded5b0f75241e4bb366b993d7ad0ef793cd9447"
# ort.min.js loads the other two files at run time, for WebGPU and WASM alike.
ort_files=(
    ort.min.js
    ort-wasm-simd-threaded.jsep.mjs
    ort-wasm-simd-threaded.jsep.wasm
)
# The npm package has no license file, so the MIT license and the notices for
# the libraries built into the WebAssembly file come from the ONNX Runtime
# repository at the same release tag, also checked by SHA-512.
ort_license_url="https://raw.githubusercontent.com/microsoft/onnxruntime/v${ort_version}"
ort_licenses=(
    "LICENSE 2803e85846b04fb0b873c7f324df43113ad7a682bf58824d6f74d431db2242f375e986c6fe13c96a61964bb3724d0d87441a452e300af99c65f8951a8df10e11"
    "ThirdPartyNotices.txt 9e67526f2e615397300e4d2b09f3e3eec70bd4d3193b38cffbb25ade558afa3419f38f973e7a9d16df7915b2a0daeba7c90a385b5695b12ba5cd0fb7d80edddc"
)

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

ort_download="$(mktemp -d)"
trap 'rm -rf "${ort_download}"' EXIT
curl -fsSL -o "${ort_download}/ort.tgz" "${ort_url}"
echo "${ort_sha512}  ${ort_download}/ort.tgz" | sha512sum --check --quiet
rm -rf "${asset_dir}/ort"
mkdir -p "${asset_dir}/ort"
tar -xzf "${ort_download}/ort.tgz" -C "${asset_dir}/ort" --strip-components=2 \
    "${ort_files[@]/#/package/dist/}"
for entry in "${ort_licenses[@]}"; do
    read -r name sha512 <<< "${entry}"
    curl -fsSL -o "${asset_dir}/ort/${name}" "${ort_license_url}/${name}"
    echo "${sha512}  ${asset_dir}/ort/${name}" | sha512sum --check --quiet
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
