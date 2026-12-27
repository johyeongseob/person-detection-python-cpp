# OpenVINO C++ Backend

This directory contains the OpenVINO C++ implementation targeting the Intel
Arc B390 integrated GPU on Ubuntu 24.04 under WSL 2.

## Environment

- WSL 2
- **Ubuntu 24.04**
- Intel Arc B390 integrated GPU
- OpenVINO C++ Runtime 2026.5.0
- Intel OpenCL/Level Zero compute runtime

Start Ubuntu 24.04 from PowerShell:

```powershell
wsl.exe -d Ubuntu-24.04
```

Enter the project and initialize the OpenVINO environment before configuring,
building, or running the C++ programs:

```bash
cd /mnt/c/Users/YOUR_WINDOWS_USERNAME/Desktop/detection
source /opt/intel/openvino/setupvars.sh
```

This command applies the OpenVINO CMake and shared-library paths to the current
shell. It does not reinstall OpenVINO. `/opt/intel/openvino` is the OpenVINO
2026.5.0 archive that DL Streamer also uses (see [DL Streamer](#dl-streamer)).
The COCO image results were measured with OpenVINO 2026.2.1 and the detector
code from before the Phase 2 buffer reuse (commit `3994390`); the current
detector gives the same accuracy and higher end-to-end throughput.

GPU availability must first be verified through the Intel compute runtime:

```bash
clinfo -l
```

Then configure, build, and run the OpenVINO device query:

```bash
cmake -S cpp/openvino -B cpp/build-openvino -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build-openvino -j
./cpp/build-openvino/list_openvino_devices
```

The output must list an OpenVINO `GPU` device before a benchmark is accepted.

## Single-image Detection

The default command runs YOLO11n person detection on COCO image `139` using
the OpenVINO IR model and Intel iGPU:

```bash
./cpp/build-openvino/detect_person_image_openvino
```

Default model and output paths:

```text
models/yolo11n/openvino/yolo11n.xml
outputs/yolo11n/images/openvino_gpu_139_person.jpg
```

The image, output, and model paths can be overridden in that order:

```bash
./cpp/build-openvino/detect_person_image_openvino \
  datasets/coco/val2017/000000000139.jpg \
  outputs/yolo11n/images/openvino_gpu_139_person.jpg \
  models/yolo11n/openvino/yolo11n.xml
```

## Files

```text
cpp/openvino/
|-- CMakeLists.txt
|-- include/
|   `-- openvino_person_detector.hpp
|-- src/
|   |-- list_openvino_devices.cpp
|   |-- openvino_person_detector.cpp
|   |-- detect_person_image_openvino.cpp
|   |-- detect_person_video_openvino.cpp
|   |-- annotate_person_video_openvino.cpp
|   `-- evaluate_coco_person_openvino.cpp
`-- README.md
```

The device query, single-image detector, video benchmark, video annotator, and
full COCO evaluator are implemented.

OpenVINO build artifacts are generated separately from the ONNX Runtime
build:

```text
cpp/build/             ONNX Runtime CPU build
cpp/build-openvino/    OpenVINO iGPU build
```

## COCO Evaluation

Run a 10-image smoke test:

```bash
./cpp/build-openvino/evaluate_coco_person_openvino --limit 10
```

Run inference on all 5,000 COCO val2017 images:

```bash
./cpp/build-openvino/evaluate_coco_person_openvino
```

Calculate COCO person-detection metrics from the saved predictions:

```bash
python evaluation/evaluate_openvino_coco_person.py
```

Generated artifacts:

```text
outputs/yolo11n/openvino_gpu_coco_val2017_person_predictions.json
results/yolo11n/openvino_gpu_coco_person_metrics.json
```

The evaluation runs on the iGPU by default. To run it on the CPU, pass the
device to both commands; the artifacts are then named `openvino_cpu_*`:

```bash
./cpp/build-openvino/evaluate_coco_person_openvino --device CPU
python evaluation/evaluate_openvino_coco_person.py --device cpu
```

Accuracy is calculated by the shared tools under `evaluation/`.

## Video Benchmark

The video benchmark also needs the GStreamer development packages:

```bash
sudo apt install -y ffmpeg libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav
```

Create the OpenVINO IR from the ONNX model, then download MOT17-04 and encode
it at 1080p, 720p, and 480p. Only the MOT17-04 files are fetched from the
official MOT17 archive:

```bash
bash scripts/prepare_yolo11n.sh
.venv/bin/python -m pip install openvino==2026.5.0 remotezip
.venv/bin/python scripts/prepare_yolo11n_openvino.py
.venv/bin/python scripts/prepare_video_mot17.py
```

Run the two pipelines on the iGPU. `--source opencv` decodes with OpenCV
`VideoCapture` (FFmpeg backend), and `--source gstreamer` decodes with a
GStreamer pipeline that hands frames to the detector through `appsink`:

```bash
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source opencv
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer
```

Pipeline C adds asynchronous inference. `--requests` sets how many infer
requests are kept in flight, and `--requests 0` uses the number OpenVINO
recommends for the chosen performance hint:

```bash
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer --requests 2
./cpp/build-openvino/detect_person_video_openvino \
  datasets/videos/mot17/MOT17-04_1080p.mp4 --source gstreamer \
  --requests 0 --hint THROUGHPUT
```

Each command processes the video 3 times and prints per-stage times and frame
latency. The summary is saved as JSON, named after the pipeline:

```text
results/yolo11n/video/MOT17-04_1080p_opencv_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_async2_openvino_gpu.json
results/yolo11n/video/MOT17-04_1080p_gstreamer_asyncauto_throughput_openvino_gpu.json
```

Other options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--device CPU\|GPU` | `GPU` | OpenVINO device |
| `--source opencv\|gstreamer` | `opencv` | Frame decoder |
| `--requests N` | `1` | Infer requests in flight; `1` is sequential, `0` is OpenVINO's recommendation |
| `--hint LATENCY\|THROUGHPUT` | device default | OpenVINO performance hint |
| `--runs N` | `3` | Number of measured runs |
| `--warmup N` | `10` | Warm-up inferences before measuring |
| `--frames N` | whole video | Frames per run; required for an `rtsp://` URL |
| `--output PATH` | derived from the video name | JSON output path |
| `--no-save` | off | Print the summary without saving JSON |

### DL Streamer

Pipeline D runs the same video through DL Streamer's `gvadetect` element.
DL Streamer 2026.3.0 is installed from Intel's apt repository and uses the
OpenVINO 2026.5.0 archive in `/opt/intel/openvino`:

```bash
sudo -E wget -qO- https://apt.repos.intel.com/edgeai/dlstreamer/GPG-PUB-KEY-INTEL-DLS.gpg \
  | sudo tee /usr/share/keyrings/dls-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/dls-archive-keyring.gpg] https://apt.repos.intel.com/edgeai/dlstreamer/ubuntu24 ubuntu24 main" \
  | sudo tee /etc/apt/sources.list.d/intel-dlstreamer.list
cd /tmp && wget -qO- https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5/linux/openvino_genai_ubuntu24_2026.5.0.0_x86_64.tar.gz | tar -xz
sudo mv openvino_genai_ubuntu24_2026.5.0.0_x86_64 /opt/intel/openvino_genai
sudo ln -sfn /opt/intel/openvino_genai /opt/intel/openvino
echo "/opt/intel/openvino/runtime/lib/intel64" | sudo tee /etc/ld.so.conf.d/openvino.conf > /dev/null
sudo ldconfig
sudo apt update && sudo apt-get install -y intel-dlstreamer=2026.3.0
```

The official guide also runs `DLS_install_prerequisites.sh`. It was skipped
here because it installs GPU driver packages, which would have replaced the
compute runtime used for pipelines A to C.

`gvadetect` reads preprocessing settings, class labels, and thresholds from the
`model_info` that `scripts/prepare_yolo11n_openvino.py` stores in the IR. Run
the benchmark with the system Python inside the DL Streamer environment:

```bash
source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
python3 scripts/benchmark_video_dlstreamer.py datasets/videos/mot17/MOT17-04_1080p.mp4
python3 scripts/benchmark_video_dlstreamer.py datasets/videos/mot17/MOT17-04_1080p.mp4 \
  --hint THROUGHPUT
```

Results are saved as
`results/yolo11n/video/MOT17-04_1080p_dlstreamer[_throughput]_openvino_gpu.json`.
The script accepts `--hint`, `--nireq`, `--backend`, `--runs`, `--warmup`,
`--frames`, `--no-count`, `--output`, and `--no-save`; `--help` describes them.

The README results were measured after 75 seconds idle for each setting,
because the laptop lowers its power limit under continuous load. The
`*_sustained_*` files come from `--runs 60`.

A ground-truth reference video for visual comparison can be created with:

```bash
.venv/bin/python evaluation/create_video_mot17_gt.py
```

### RTSP Input

Both benchmarks also read an `rtsp://` URL, so a recorded video can stand in
for a 30 fps camera. Download [MediaMTX](https://github.com/bluenviron/mediamtx)
(v1.23.0 was used) outside the repository and start it from its own folder,
because it writes TLS files to the current directory:

```bash
mkdir -p ~/tools/mediamtx && cd ~/tools/mediamtx
curl -fL https://github.com/bluenviron/mediamtx/releases/download/v1.23.0/mediamtx_v1.23.0_linux_amd64.tar.gz | tar xz
./mediamtx
```

In a second terminal, stream MOT17-04 in a loop at its real frame rate. The
default path is the file name, here `rtsp://127.0.0.1:8554/MOT17-04_1080p`:

```bash
bash scripts/stream_rtsp.sh 1080p
```

In a third terminal, run the pipelines on the stream. A stream has no end, so
`--frames` sets how many frames each run processes (1,050 is one loop):

```bash
url=rtsp://127.0.0.1:8554/MOT17-04_1080p
./cpp/build-openvino/detect_person_video_openvino $url --source gstreamer --frames 1050
./cpp/build-openvino/detect_person_video_openvino $url --source gstreamer --frames 1050 \
  --requests 0 --hint THROUGHPUT

source /opt/intel/dlstreamer/scripts/setup_dls_env.sh
python3 scripts/benchmark_video_dlstreamer.py $url --frames 1050
python3 scripts/benchmark_video_dlstreamer.py $url --frames 1050 --hint THROUGHPUT
```

RTSP input needs `--source gstreamer`. The results add missed frames and the
latency from a frame's arrival to its detections, and are saved as
`results/yolo11n/video/rtsp_MOT17-04_1080p_*.json`. For a stream, the DL
Streamer script skips the first 90 frames instead of 10, because `gvadetect`
compiles the model after the stream has started.

[`scripts/benchmark_rtsp_streams.py`](../../scripts/benchmark_rtsp_streams.py)
runs several streams at once, one pipeline process per stream, and reports
whether every stream keeps 30 fps without missed frames. It was only tried
with 1 and 2 streams, and no results from it are reported:

```bash
python3 scripts/benchmark_rtsp_streams.py --pipeline C --streams 1,2,4,8
```

### Demo GIF

The README demo GIF shows detections on four Intel sample videos
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
`annotate_person_video_openvino` draws the detections on every frame and saves
the video under `outputs/yolo11n/videos/`. Frames wider than 960 pixels are
scaled down after detection so the boxes stay readable. It is not a benchmark.

```bash
bash scripts/prepare_video_samples.sh
for video in classroom worker-zone-detection people-detection person-bicycle-car-detection; do
  ./cpp/build-openvino/annotate_person_video_openvino \
    datasets/videos/intel_sample_videos/${video}.mp4
done
.venv/bin/python evaluation/create_video_demo_gif.py
```

The last command combines a 6-second clip of each video into a 2x2 grid and
saves `images/video_demo.gif`.
