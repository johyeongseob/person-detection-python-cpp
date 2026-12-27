# Browser Demo

**Live demo:** <https://johyeongseob.com/person-detection-python-cpp/>

YOLO11n person detection in the browser. The project overview is in the
[README](../README.md).

The same YOLO11n model also runs in the browser with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) 1.31.1: on the
visitor's GPU through WebGPU, or on the CPU through WebAssembly (WASM) when
WebGPU is not available. Videos, images, and the webcam stream stay on the
device and are not uploaded. ONNX Runtime Web is served from this site with
the model, so the page loads nothing from other sites.

- **Processing:** preprocessing and post-processing are rewritten in
  JavaScript to follow the C++ detector: letterbox resize with gray (114)
  padding, the `person` class only, confidence threshold **0.25**, and NMS IoU
  threshold **0.70**.
- **Inputs:** the four Intel sample videos, a local video or image file, or a
  webcam. On devices with more than one camera, such as phones, a button
  switches between the front and back cameras.
- **Display:** the video plays at its own frame rate, and the boxes of the
  latest detection are drawn over it until the next detection replaces them.
  When detection is slower than the video, the frames in between are not
  detected.

## Check Against the C++ Detector

The browser detector was compared with the C++ ONNX Runtime detector on the
first 50 COCO val2017 images in file-name order. A box matches when its IoU
with a C++ box is at least 0.5; an image passes when every box matches with
score differences up to 0.001 and coordinate differences up to 0.5 px.

| Backend | Images passed | Person boxes (C++ / browser / matched) | Max score difference | Max box difference |
| --- | ---: | ---: | ---: | ---: |
| WebGPU | 44 / 50 | 139 / 139 / 139 | 0.012 | 1.6 px |
| WASM | 44 / 50 | 139 / 139 / 139 | 0.012 | 1.6 px |

Both backends differ on the same 6 images, so the differences come from the
input rather than the backend. On 2 images, the browser applies the JPEG color
profile and decodes different pixels. On the other 4, the decoded pixels are
identical, so the difference arises in the 640 x 640 resize; OpenCV computes
the bilinear resize in fixed-point arithmetic and the demo in floating point.

## Reference Speed

Measured on the development laptop (Intel Core Ultra X7 358H, Intel Arc B390
iGPU, Chromium-based browser). Browser speed depends on the device and
browser, and it is not comparable with the
[native video benchmark](../README.md#phase-2-video-pipeline-on-intel-igpu),
which uses a different engine and controlled measurement conditions.

One 1080p MOT17-04 frame, median of 20 runs:

| Backend | Preprocess | Inference | Postprocess |
| --- | ---: | ---: | ---: |
| WebGPU | 2.8 ms | 13.4 ms | 0.6 ms |
| WASM (1 thread) | 2.7 ms | 183.1 ms | 0.5 ms |

Sample videos with WebGPU (detections per second and latency from copying a
frame to drawing its boxes, averaged over 30 frames):

| Video | Video frame rate | Detections per second | Latency |
| --- | ---: | ---: | ---: |
| `classroom` (1080p) | 30 | 29 | 32 ms |
| `worker-zone-detection` (1080p) | 60 | 35 | 29 ms |
| `people-detection` (768 x 432) | 12 | 12 | 24 ms |

With WASM, `people-detection` was detected about 6 times per second with
about 190 ms latency. GitHub Pages cannot send the cross-origin isolation
headers that multithreaded WASM requires, so WASM runs on one thread.

Overlapping the next frame's copy and preprocessing with the current
inference, as in pipeline C, was tried and reverted: in the browser both the
frame read-back from the video and WebGPU inference use the GPU. Inference
rose from about 15 ms to 24 ms, and the 1080p `classroom` video was detected
only about 10 times per second.

## Run Locally

Copy the model, the sample videos, and the ONNX Runtime Web files into
`browser-demo/assets/`, then serve the folder. Run the commands from the
repository root. The ONNX Runtime Web package is
downloaded from npm and checked against its published SHA-512:

```bash
bash scripts/prepare_browser_demo.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory browser-demo
```

Open <http://127.0.0.1:8000/>. WebGPU and the webcam need a secure context,
which `localhost` and `127.0.0.1` provide.

To repeat the check against the C++ detector, build the C++ programs
([`cpp/README.md`](../cpp/README.md)), put COCO val2017 images in
`datasets/coco/val2017/`, record the C++ detections, and serve the repository
root:

```bash
python3 evaluation/create_browser_demo_reference.py
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8000/browser-demo/compare.html> and run the check.

The [`Browser Demo`](../.github/workflows/browser-demo.yml) workflow builds the
site with `scripts/prepare_browser_demo.sh --site` on each push to `main`
and publishes it to GitHub Pages.
