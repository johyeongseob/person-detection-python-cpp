# Phase 2: Video Pipeline on Intel iGPU, Details

How the video pipelines were measured, and what each step changed. The summary
chart and throughput tables are in the
[README](../README.md#phase-2-video-pipeline-on-intel-igpu). The videos are
prepared in [`docs/setup.md`](setup.md#videos), and the commands to run the
benchmarks are in
[`cpp/openvino/README.md`](../cpp/openvino/README.md#video-benchmark).

The model is the official Ultralytics YOLO11n, used without further training,
exported to ONNX and then to OpenVINO IR (see
[`docs/setup.md`](setup.md#yolo11n)).

## Measurement Setup

| Item | Setting |
| --- | --- |
| Video | MOT17-04: 1,050 frames at 30 fps, a crowded street at night from a fixed high camera. H.264 at 1080p, 720p, and 480p with identical settings |
| Throughput | Frames divided by wall time, from decoding to final detections |
| Frame latency | From reading a frame until its detections are ready |
| Runs | Mean of 3 runs after 10 warm-up frames, no output video written |
| Detection | Confidence 0.25, NMS IoU 0.70, input size 640 |
| Hardware | Intel Core Ultra X7 358H (Arc B390 iGPU), AC power, Windows *Best performance* mode |
| Software | WSL 2 Ubuntu 24.04, Intel GPU compute runtime 26.40, OpenVINO 2026.5.0, OpenCV 4.6.0 |
| GStreamer | 1.24.2 for pipelines A to C; 1.28.8, bundled with DL Streamer 2026.3.0, for pipeline D |

The laptop lowers its power limit after 20 to 30 seconds of heavy load, which
cut throughput by up to 25% in back-to-back runs, so every setting starts
after 75 seconds idle. Throughput under continuous load is measured
[below](#sustained-load).

Terms used in the tables:

- **Sequential inference (A, B):** each frame waits for its inference result
  before the next frame is prepared, so the CPU and the iGPU take turns.
- **Infer requests (C, D):** the number of frames whose inference can be in
  flight at the same time. With 2 or more, the CPU prepares the next frame
  while the iGPU runs inference on the current one.
- **THROUGHPUT hint:** an OpenVINO setting that favors frames per second over
  the delay of each frame. It splits the iGPU into 2 streams, so two
  inferences run at the same time. The default LATENCY hint uses one stream.

## GStreamer Decoding

Per-frame stage times at 1080p (mean):

| Pipeline | Decode | Preprocess | Inference | Postprocess | Frame | CPU cores used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A. OpenCV | 0.89 ms | 0.66 ms | 2.74 ms | 0.43 ms | 4.72 ms | 5.1 of 16 |
| B. GStreamer | 0.04 ms | 0.69 ms | 2.44 ms | 0.44 ms | 3.62 ms | 6.5 of 16 |

In pipeline B, decoding runs ahead in GStreamer threads behind the `queue`, so
*Decode* is only the time spent waiting for the next frame. The gain grows with
resolution because decoding cost grows with it: at 1080p, about 1.1 ms of
decoding moves off the critical path, at the cost of more CPU time. Inference
is now about two thirds of each frame.

## Asynchronous Inference

In pipelines A and B, `infer()` blocks: the CPU waits while the iGPU runs
inference, and the iGPU waits while the CPU decodes, preprocesses, and
postprocesses. Pipeline C keeps several infer requests in flight with
`start_async()`. While the iGPU runs inference on one frame, the CPU prepares
the next frame and postprocesses the previous one. Results are collected in
frame order, and each infer request owns its own reused buffers. Detection
counts are identical to sequential inference.

- **Two infer requests** remove the idle time on both sides: +42% to +46% over
  pipeline B.
- **OpenVINO's THROUGHPUT hint** additionally splits the iGPU into 2 streams
  that run two inferences at the same time, and recommends 4 infer requests.
  This adds about 50% at 480p and 720p.
- **At 1080p** the hint adds 28%. The CPU now uses 12 of 16 cores, and
  decoding is the CPU work that grows with resolution, so the bottleneck moves
  from the iGPU to CPU decoding.

Infer requests and frame latency (1080p):

| Pipeline | Throughput | Frame latency (mean) | Frame latency (p95) | CPU cores used |
| --- | ---: | ---: | ---: | ---: |
| A. Sequential, OpenCV | 211.9 fps | 4.72 ms | 5.66 ms | 5.1 |
| B. Sequential, GStreamer | 275.9 fps | 3.62 ms | 4.42 ms | 6.5 |
| C. 2 requests | 392.4 fps | 6.88 ms | 8.11 ms | 9.9 |
| C. 4 requests | 392.8 fps | 11.90 ms | 13.55 ms | 9.8 |
| C. THROUGHPUT hint, 2 requests | 436.6 fps | 6.06 ms | 7.96 ms | 10.8 |
| C. THROUGHPUT hint, 4 requests | **501.6 fps** | 9.05 ms | 12.89 ms | 12.0 |
| C. THROUGHPUT hint, 8 requests | 515.5 fps | 16.35 ms | 21.11 ms | 12.2 |

With a single iGPU stream (the default LATENCY hint), more than 2 requests only
add queueing: 4 requests give the same throughput as 2 at almost twice the
latency. With 2 streams, 4 requests keep both streams busy. 8 requests add 3%,
which is within the run-to-run spread, at almost twice the latency. The
THROUGHPUT hint with 2 requests has the lowest latency of the asynchronous
settings, and with 4 requests the best balance of throughput and latency.
Every setting stays well within the 33 ms frame interval of a 30 fps camera.

## DL Streamer (Pipeline D)

[DL Streamer](https://github.com/open-edge-platform/dlstreamer) is Intel's
GStreamer framework for video analytics. Its `gvadetect` element does
preprocessing, OpenVINO inference, and YOLO11 post-processing in one element.
Pipeline D keeps the decoder front end of pipelines B and C and replaces the
C++ detector with `gvadetect`, using the same OpenVINO IR. Its default settings
match pipeline C with 2 requests: the LATENCY hint with 2 infer requests.

| Resolution | C, 2 requests | D, default | C, THROUGHPUT | D, THROUGHPUT |
| --- | ---: | ---: | ---: | ---: |
| 480p | 436.5 fps | 420.1 fps | **660.8 fps** | 491.8 fps |
| 720p | 432.4 fps | 399.8 fps | **647.8 fps** | 465.5 fps |
| 1080p | 392.4 fps | 365.1 fps | **501.6 fps** | 418.5 fps |
| C vs D | +4% to +8% | | +20% to +39% | |

- With the default settings, the hand-written pipeline is 4% to 8% faster.
  With the THROUGHPUT hint, it is 20% to 39% faster: the hint raises pipeline
  D by 15% to 17%, against 28% to 51% for pipeline C with 4 requests.
  `gvadetect` reached its best throughput while using fewer CPU cores (7.7 to
  11.0, against 11.3 to 12.0 for pipeline C), so the gap is not explained by
  CPU time alone. Its internal stages were not profiled.
- The two pipelines prepare the input differently. `gvadetect` takes the
  decoder's I420 frames directly and preprocesses them with OpenCV on the CPU,
  while pipeline C converts frames to BGR first. Person detections differ by
  at most 1% (17,614 / 17,798 / 17,574 against 17,634 / 17,622 / 17,481).
- `gvadetect` has no option to keep only one class, so it post-processes all
  80 COCO classes, and only `person` detections are counted. Detections are
  counted in a separate, untimed run.
- In a quick check, `pre-process-backend=ie`, which moves resizing into the
  OpenVINO model, changed throughput by less than 5%. Hardware video decoding
  (VA-API) is not available in this WSL 2 setup, so decoding stays on the CPU
  in every pipeline.

## Sustained Load

Each setting above runs for about 10 seconds after an idle period. For
continuous video, the 1080p THROUGHPUT settings were also run 60 times in a
row (about 3 minutes):

| 1080p, THROUGHPUT hint | First 3 runs | Last 20 runs | Change |
| --- | ---: | ---: | ---: |
| C, 4 requests | 513.9 fps | 397.9 fps | -23% |
| D, DL Streamer | 421.1 fps | 320.8 fps | -24% |

As noted in the [measurement setup](#measurement-setup), throughput drops when
the power limit is lowered, then stays roughly level. Pipeline C stays 24%
ahead of pipeline D under continuous load.

## RTSP Camera Input

The results above read a file as fast as possible. A camera instead sends 30
frames per second, so the question becomes whether a pipeline keeps up, and how
long each frame waits for its detections. To test this without a camera, the
recorded 1080p MOT17-04 video is streamed over RTSP in real time:
[MediaMTX](https://github.com/bluenviron/mediamtx) v1.23.0 serves the stream,
and ffmpeg loops the file into it at 30 fps, sending the H.264 data unchanged
([`scripts/stream_rtsp.sh`](../scripts/stream_rtsp.sh)). Server and pipeline
run on the same laptop. The pipelines read the stream with `rtspsrc` over TCP;
only the file reader is replaced, and decoding and everything after it are
unchanged.

- **Frames:** each run processes 1,050 frames, one full loop of the video.
  Person detections are identical to the file input (17,481 for B and C, 17,574
  for D), so every frame arrives and is decoded completely.
- **Missed frames:** counted from gaps in the frame timestamps.
- **Latency:** from a frame's arrival at the receiver until its detections are
  ready. `rtspsrc` timestamps each frame from the time its data arrived.
  Encoding and sending on the camera side are not included.
- **Runs:** measured as in the [setup](#measurement-setup), but timed from the
  first frame, so connecting and waiting for the first keyframe are excluded.
  One stream (one camera) was measured; several streams at once were not.

| 1080p, one RTSP stream | Frames per second | Missed frames | Latency (mean) | Latency (p95) | Latency (max) | CPU cores used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B. Sequential inference | 30.02 | 0 | 45.7 ms | 50.1 ms | 58.5 ms | 0.6 |
| C. THROUGHPUT hint, 4 requests, before the change below | 30.03 | 0 | 175.0 ms | 179.5 ms | 185.6 ms | 0.6 |
| C. THROUGHPUT hint, 4 requests | 30.03 | 0 | **46.1 ms** | 50.4 ms | 78.4 ms | 0.5 |
| D. DL Streamer, default settings | 30.00 | 0 | 45.5 ms | 50.1 ms | 62.5 ms | 0.6 |
| D. DL Streamer, THROUGHPUT hint | 30.00 | 0 | 45.4 ms | 49.7 ms | 57.4 ms | 0.6 |

- **All pipelines keep up** with one 30 fps camera, with no missed frames and a
  latency of about 46 ms. Preprocessing, inference and postprocessing take
  4 to 5 ms of it. The rest is the time before a frame reaches the detector:
  depayloading, decoding, and the queue behind the decoder.
- **Collecting results as soon as they finish:** pipeline C first collected a
  result only when all 4 infer requests were in use. With a file, frames are
  always ready, so this costs nothing. With a camera, a new frame comes only
  every 33 ms, so each result waited for 3 more frames to arrive, and latency
  rose to 175 ms. Pipeline C now checks for finished requests while it waits
  for the next frame, which brought latency down to 46 ms (3.8x lower) with
  the same 4 requests. File-input throughput did not change.
- **DL Streamer start-up:** `gvadetect` compiles the model when the pipeline
  starts. A file simply waits, but a camera keeps sending, so the frames that
  arrive in the first 1.2 seconds queue up, and the first frames waited up to
  1.25 seconds for their detections. The D results skip the first 3 seconds
  of each run; the C++ pipelines compile the model before connecting.
- **Not measured:** how many cameras one iGPU can serve at once. One stream
  uses about 6% of pipeline C's 1080p file throughput (501.6 fps), so about 16
  streams is only a theoretical upper bound; per-stream decoding on the CPU
  would likely lower it.

The pre-change result is kept in
[`results/yolo11n/video/before_early_collection/`](../results/yolo11n/video/before_early_collection/).
Commands are in [`cpp/openvino/README.md`](../cpp/openvino/README.md#rtsp-input).

## OpenVINO Version

OpenVINO 2026.5.0 was chosen because DL Streamer 2026.3.0 uses it. Pipelines
B and C were also measured with OpenVINO 2026.2.1 in the same way
([results](../results/yolo11n/video/openvino_2026.2/)). Detections were
identical, and throughput differed by at most 2%, except +6% for pipeline C at
720p.

## Buffer Reuse

The first video measurements showed preprocessing taking longer than
inference, and throughput changing from run to run. Counting page faults showed
why: the detector allocated new letterbox, blob, and input-tensor buffers for
every frame, and glibc returned these multi-megabyte buffers to the operating
system after each frame, causing about 1,800 page faults per frame.

The detector now allocates these buffers once. It letterboxes into a reused
canvas and writes the normalized RGB planes directly into the input tensor
owned by the OpenVINO infer request, so no intermediate blob or copy is needed.
Detections are unchanged: the old and new detectors produced identical boxes
and scores on both CPU and iGPU.

| Pipeline A, 480p, iGPU | Before | After |
| --- | ---: | ---: |
| Page faults per run (1,050 frames) | 1,933,586 | 60,539 |
| Preprocess | 4.15 ms | 0.63 ms |
| Inference | 3.19 ms | 2.48 ms |
| Frame time | 8.20 ms | 3.76 ms |
| Throughput | 122.0 fps | **266.7 fps (2.2x)** |

Page faults were counted with `/usr/bin/time` over one run. The video results
are stored in [`results/yolo11n/video/`](../results/yolo11n/video/), and the
measurements taken before this change are kept in
[`results/yolo11n/video/before_buffer_reuse/`](../results/yolo11n/video/before_buffer_reuse/).
The before/after numbers and the Phase 1 COCO image results were measured with
OpenVINO 2026.2.1, before the final video measurement, and are kept as
originally reported.
