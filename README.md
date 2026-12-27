# Real-Time Person Detection on Intel iGPU

**[Live demo](https://johyeongseob.com/person-detection-python-cpp/)**: YOLO11n
person detection running on your own device in the browser (ONNX Runtime Web,
WebGPU).\
**Privacy:** webcam frames and files are processed locally and never uploaded.

![YOLO11n person detection on four Intel sample videos](images/video_demo.gif)

*Person boxes at confidence 0.25 or higher. Clips: `classroom`,
`worker-zone-detection`, `people-detection`, and `person-bicycle-car-detection`
from the Intel IoT DevKit [sample videos](https://github.com/intel-iot-devkit/sample-videos)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), trimmed, scaled,
and annotated.*

YOLO11n person detection in C++ with OpenVINO, on an Intel Arc B390 iGPU.

- **Phase 1: Image detection.** The detector was ported from Python/PyTorch to
  C++ (ONNX Runtime and OpenVINO) and evaluated on COCO val2017. Model latency
  on the iGPU is 5.10x lower than PyTorch on the CPU, with the same accuracy.
- **Phase 2: Video pipeline.** GStreamer decoding and asynchronous inference
  raised 1080p throughput from 211.9 to 501.6 FPS (2.37x). The pipeline is
  compared with Intel DL Streamer and extended to RTSP camera input.

## Phase 1: Image Detection on COCO

![YOLO11n person detection comparison](images/comparison.gif)

*Images from COCO val2017. Ground truth in green; Python, C++, and OpenVINO
predictions in blue at confidence 0.25 or higher.*

### Benchmark Results

All implementations evaluated the COCO val2017 `person` category over **5,000**
images with an input size of **640**, batch size **1**, confidence threshold **0.001**, NMS IoU threshold **0.70**, and at most **100** detections per image.


<table width="100%">
  <thead>
    <tr>
      <th>Metric</th>
      <th>Python CPU</th>
      <th>C++ CPU</th>
      <th>OpenVINO iGPU</th>
      <th>&Delta; (OpenVINO/Python)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Person AP@[0.50:0.95]</td>
      <td align="right">0.5292</td>
      <td align="right">0.5338</td>
      <td align="right">0.5338</td>
      <td align="right">+0.0046</td>
    </tr>
    <tr>
      <td>Model latency</td>
      <td align="right">29.50 ms</td>
      <td align="right">23.01 ms</td>
      <td align="right">5.79 ms</td>
      <td align="right">5.10x</td>
    </tr>
    <tr>
      <td>End-to-end throughput</td>
      <td align="right">22.94 img/s</td>
      <td align="right">20.39 img/s</td>
      <td align="right">47.69 img/s</td>
      <td align="right">2.08x</td>
    </tr>
  </tbody>
</table>

Model export, evaluation setup, metric definitions, and per-metric accuracy
are in [`docs/phase1-image.md`](docs/phase1-image.md).

## Phase 2: Video Pipeline on Intel iGPU

The OpenVINO C++ detector processes video frames on the Intel Arc B390 iGPU.
The frame pipeline is changed one step at a time (A to C) and compared with
Intel's DL Streamer (D). All results use the MOT17-04 video and are the mean
of 3 runs, each started after 75 seconds idle. The demo at the
[top](#real-time-person-detection-on-intel-igpu) shows this detector on four
sample videos.

![Video pipeline throughput by resolution](images/video_throughput.png)

The chart is created from the result files with
[`evaluation/create_video_throughput_chart.py`](evaluation/create_video_throughput_chart.py).

Throughput (frames per second):

| Pipeline | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| A. OpenCV `VideoCapture` (FFmpeg), sequential inference | 291.5 | 264.1 | 211.9 |
| B. GStreamer `queue` + `appsink`, sequential inference | 303.9 | 295.3 | 275.9 |
| C. B + asynchronous inference, 2 infer requests | 436.5 | 432.4 | 392.4 |
| C. B + asynchronous inference, THROUGHPUT hint, 4 infer requests | **660.8** | **647.8** | **501.6** |
| D. DL Streamer `gvadetect`, default settings | 420.1 | 399.8 | 365.1 |
| D. DL Streamer `gvadetect`, THROUGHPUT hint | 491.8 | 465.5 | 418.5 |
| Best (C) vs A | 2.27x | 2.45x | 2.37x |

Each step of pipelines A to C against the previous one:

| Step | 480p | 720p | 1080p |
| --- | ---: | ---: | ---: |
| GStreamer decoding (A to B) | +4% | +12% | +30% |
| Asynchronous inference, 2 requests (B to C) | +44% | +46% | +42% |
| THROUGHPUT hint, 4 requests | +51% | +50% | +28% |

- **GStreamer decoding (A to B):** decoding runs ahead in GStreamer threads,
  so the detector rarely waits for a frame: +30% at 1080p, where decoding
  costs the most.
- **Asynchronous inference (B to C):** the CPU prepares the next frame while
  the iGPU runs inference: +42% with 2 requests. OpenVINO's THROUGHPUT hint
  with 4 requests adds 28% more at 1080p, where CPU decoding becomes the limit.
- **DL Streamer (D):** with the same model, the hand-written pipeline is 4% to
  8% faster with default settings and 20% to 39% faster with the THROUGHPUT
  hint.
- **RTSP camera input:** every pipeline keeps up with a 1080p, 30 fps stream
  with no missed frames. Collecting finished results without waiting for the
  next frames cut pipeline C's latency from 175 to 46 ms.

Measurement setup, per-stage times, infer request settings, sustained load,
RTSP details, and the buffer reuse fix are in
[`docs/phase2-video.md`](docs/phase2-video.md). Commands are in
[`cpp/openvino/README.md`](cpp/openvino/README.md#video-benchmark).

## Browser Demo

**Live demo:** <https://johyeongseob.com/person-detection-python-cpp/>

The same YOLO11n model also runs in the browser with ONNX Runtime Web 1.31.1:
on the visitor's GPU through WebGPU, or on the CPU through WebAssembly (WASM)
when WebGPU is not available. Videos, images, and the webcam stream stay on
the device and are not uploaded. Preprocessing and post-processing follow the
C++ detector, and the browser's detections match the C++ detector's on the
first 50 COCO val2017 images within 1.6 px.

How it works, the check against the C++ detector, reference speed, and how to
run it locally are in [`browser-demo/README.md`](browser-demo/README.md).

## Repository Layout

```text
.
|-- .github/workflows/       C++ CI and the browser demo deployment
|-- configs/                 Shared experiment settings
|-- python/                  Python programs, dependencies, and documentation
|-- cpp/                     C++17, CMake, and C++ documentation
|-- web/                     Browser interface for the C++ HTTP server
|-- browser-demo/            In-browser demo with ONNX Runtime Web
|-- docs/                    Phase 1 and Phase 2 measurement details
|-- scripts/                 Model, video, RTSP, and demo preparation scripts
|-- evaluation/              Shared COCO evaluation and comparison tools
|-- datasets/                Downloaded data and dataset utilities
|-- models/                  Models shared by Python and C++
|-- outputs/                 Generated images and raw predictions
|-- results/                 Compact evaluation summaries tracked by Git
|-- images/                  Images and charts shown in the documentation
|-- .gitignore
|-- LICENSE                  AGPL-3.0
`-- README.md
```

Datasets, model weights, and generated outputs are excluded from Git. Python
and C++ share the same `configs/`, `datasets/`, `models/`, and `outputs/`
directories to support fair comparisons.

## Setup

The shared environment, COCO data, YOLO11n model, and configuration are
described in [`docs/setup.md`](docs/setup.md). Commands for each runtime are in
[`python/README.md`](python/README.md), [`cpp/README.md`](cpp/README.md), and
[`cpp/openvino/README.md`](cpp/openvino/README.md).

## Citation

This project uses Ultralytics YOLO11, the Microsoft COCO dataset, and the
MOT17 benchmark. MOT17 is distributed under the
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) license;
only MOT17-04 is used, for non-commercial benchmarking. The video demo and the
browser demo use the Intel IoT DevKit
[sample videos](https://github.com/intel-iot-devkit/sample-videos), licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ONNX Runtime
and ONNX Runtime Web are licensed under the MIT License, and OpenVINO under the
Apache License 2.0. The browser demo site includes the ONNX Runtime license and
third-party notices.

```bibtex
@software{yolo11_ultralytics,
  author = {Glenn Jocher and Jing Qiu},
  title = {Ultralytics YOLO11},
  version = {11.0.0},
  year = {2024},
  url = {https://github.com/ultralytics/ultralytics},
  orcid = {0000-0001-5950-6979, 0000-0003-3783-7069},
  license = {AGPL-3.0}
}

@inproceedings{lin2014microsoft,
  title = {Microsoft COCO: Common Objects in Context},
  author = {Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and
            Hays, James and Perona, Pietro and Ramanan, Deva and
            Doll{\'a}r, Piotr and Zitnick, C. Lawrence},
  booktitle = {European Conference on Computer Vision},
  pages = {740--755},
  year = {2014},
  organization = {Springer}
}

@article{milan2016mot16,
  title = {{MOT16}: A Benchmark for Multi-Object Tracking},
  author = {Milan, Anton and Leal-Taix{\'e}, Laura and Reid, Ian and
            Roth, Stefan and Schindler, Konrad},
  journal = {arXiv preprint arXiv:1603.00831},
  year = {2016}
}
```
