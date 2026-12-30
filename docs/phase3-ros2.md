# Phase 3: Person Detection as a ROS 2 Node, Details

> **Draft.** First measurement cycle (milestones M0 to M3). The README section,
> optimizations (M4) and an rviz2 demo are still to come.

Phase 3 runs the Phase 2 detector as a ROS 2 node and compares it with the
OpenVINO YOLOv8 node of Intel's
[Robotics AI Suite](https://github.com/open-edge-platform/robotics-ai-suite)
(the `ros-jazzy-openvino-yolov8` package, called "the OEP node" below). Both
nodes run the same YOLO11n OpenVINO IR on the iGPU and get the same frames, so
the difference is how each node is built. Installing ROS 2 and the OEP node,
building the nodes, and running the benchmark are in
[`ros2/README.md`](../ros2/README.md).

## What Is Measured

Every run uses three processes, and only the detector changes:

```
video_publisher --/camera/image_raw--> detector --results--> latency_monitor
```

| Detector | Input | Result topic | Result message |
| --- | --- | --- | --- |
| R0: none | — | `/camera/image_raw` (the frames themselves) | `sensor_msgs/Image`, 6.2 MB |
| OEP node | `sensor_msgs/Image` | `/pipeline1/camera/image_raw/yolo_frame` | `yolo_msgs/YoloFrame`, 6.2 MB (detections and the full input image) |
| This repository's node | `sensor_msgs/Image` | `/person_detector/detections` | `vision_msgs/Detection2DArray`, 7 KB |

- **R0** has no detector: the monitor subscribes to the frames directly. It is
  the cost of moving a 1080p frame through ROS 2 once, the floor for any
  detector.
- **[`video_publisher`](../ros2/src/person_detection_ros/src/video_publisher.cpp)**
  decodes the video with OpenCV and publishes each frame as a bgr8
  `sensor_msgs/Image`. `header.stamp` is set right after decoding, so latency
  starts "from reading a frame", as in Phase 2. It starts only once a
  subscriber is connected and saves the stamp of every frame it published.
- **[`latency_monitor`](../ros2/src/person_detection_ros/src/latency_monitor.cpp)**
  records when each result arrives. It reads `header.stamp` straight from the
  serialized message without deserializing it, so the same node measures every
  message type, and a 6 MB message costs it no more than receiving it. (The
  Python `ros2 topic hz` showed 1.9 Hz on the OEP node's 6 MB results while a
  C++ subscriber received 30 per second.)
- **[`person_detector`](../ros2/src/person_detection_ros/src/person_detector_node.cpp)**
  is this repository's node. It wraps the same `OpenVinoPersonDetector` as the
  Phase 1 and 2 programs (letterbox to 640x640, OpenVINO inference,
  person-only postprocessing with NMS) and publishes person boxes only. This
  first version runs inference synchronously in the subscription callback, one
  frame at a time on one infer request, like Phase 2 pipeline A.
- **The OEP node** runs with
  [`oep_yolov8_benchmark.toml`](../ros2/configs/oep_yolov8_benchmark.toml): GPU,
  LATENCY mode, one infer request, the annotated `video` topic off.
  [`oep_yolov8_pipeline.toml`](../ros2/configs/oep_yolov8_pipeline.toml) is the
  same with that topic on, to view it in rviz2.

## Measurement Setup

| Item | Setting |
| --- | --- |
| Video | MOT17-04 1080p, 1,050 frames, as in Phase 2 |
| Input rate | 30 fps (a camera) and the maximum rate (as fast as decoding allows, to find the throughput limit) |
| Throughput | Results received divided by the time from the first timed frame's stamp to the last result's arrival |
| Latency | Result arrival minus `header.stamp`: from a decoded frame to its detections, including every ROS 2 transfer |
| Missed frames | Timed frames whose result never arrived |
| CPU cores used | Process CPU time divided by wall time, per process |
| Runs | Mean of 3 runs. The first 10 and the last 30 frames are not timed (1,010 timed frames) |
| QoS | Reliable, keep last 10, on every topic |
| Detection | Ours: confidence 0.25, NMS IoU 0.70, person only. OEP node: confidence 0.5, NMS 0.5, all 80 classes (fixed in its code) |
| Hardware | Intel Core Ultra X7 358H (Arc B390 iGPU), AC power |
| Software | WSL 2 Ubuntu 24.04, ROS 2 Jazzy (rclcpp 28.1.24, rmw_fastrtps_cpp 8.4.6, Fast DDS 2.14.8), OpenVINO 2026.5.0, OpenCV 4.6.0, ros-jazzy-openvino-yolov8 2.3 |

Before the timed runs, the benchmark sends 30 untimed frames through the
detector. This warms up the iGPU and is needed for the OEP node, which creates
its result publisher only when its first result is ready.

**Why the last 30 frames are not timed.** In the first measurements the last
dozen frames of a run were delayed by up to 1.2 s, never frames in the middle.
The likely cause: a 6 MB frame travels as many UDP fragments, and when one of
the last frames loses a fragment, no later frame reveals the gap, so it is
resent only after the reliable writer's next heartbeat. A live camera never
ends, so these frames are left out, like the warm-up frames.

## Results

**30 fps input**

| Detector | Throughput | Latency p50 | Latency mean / p95 / max | Missed (3 runs) | Detector CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0: none | 29.9 fps | 24.4 ms | 35.4 / 135.6 / 281.2 ms | 0 / 0 / 0 | — |
| OEP node | 29.9 fps | 82.6 ms | 104.0 / 218.5 / 399.0 ms | 0 / 1 / 0 | 1.21 cores |
| This repository | 29.9 fps | **28.4 ms** | 31.3 / 49.8 / 273.1 ms | 0 / 0 / 0 | **0.20 cores** |

**Maximum input rate**

| Detector | Throughput | Latency p50 | Latency mean / p95 / max | Missed (3 runs) | Detector CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| R0: none | 370.2 fps | 18.6 ms | 18.3 / 23.0 / 44.6 ms | 194 / 191 / 200 | — |
| OEP node | 111.7 fps | 100.1 ms | 102.8 / 133.0 / 172.6 ms | 687 / 692 / 681 | 1.66 cores |
| This repository | **185.8 fps** | **29.8 ms** | 30.1 / 34.3 / 57.1 ms | 438 / 571 / 593 | 0.70 cores |

The video publisher used 0.27 cores at 30 fps and about 2 cores at the maximum
rate in every row. At the maximum rate the publisher is faster than any
detector, so frames are dropped by design: with keep last 10, the oldest
queued frame is replaced. Results are in
[`results/yolo11n/ros2/`](../results/yolo11n/ros2/).

What the numbers show:

- **This repository's node is 1.66 times faster than the OEP node** at the
  maximum rate, with 2.9 times lower median latency at 30 fps and one sixth of
  the CPU.
- **Detection adds about 4 ms.** At 30 fps the median latency is 24.4 ms
  without a detector and 28.4 ms with ours, close to the 4.4 ms its log reports
  per frame (preprocess 0.77, inference 3.20, postprocess 0.39 ms). Most of the
  latency is moving the 1080p frame through ROS 2.
- **The OEP node's result carries the full image.** Each `yolo_frame` is
  another 6.2 MB message, so the frame crosses ROS 2 twice. This is likely the
  largest part of its extra latency; it has not been measured separately.
- **ROS 2 costs this node about 12% of its Phase 2 throughput:** 185.8 fps
  against 211.9 fps for Phase 2 pipeline A, which also runs inference
  synchronously.

## Open Issues

- **30 fps runs vary.** The mean latency of the three OEP runs was 80, 150 and
  82 ms, and p95 and maximum values jump between runs, so the 30 fps
  comparison uses the median. R0 is also slower at 30 fps (mean 35.4 ms) than
  at the maximum rate (18.3 ms). Not yet explained; candidates are UDP fragment
  retransmission of the 6 MB frames in the default Fast DDS transport, and
  CPU power states between frames at 30 fps. To check in M4 with shared-memory
  transport.
- **Idle time between settings.** Phase 2 waited 75 seconds idle before every
  setting because the laptop lowers its power limit after 20 to 30 seconds of
  heavy load. These runs did not; the maximum-rate runs last about 3 to 9
  seconds each.
- **Detection settings differ.** The OEP node's thresholds and class list are
  fixed in its code, so its detections are not directly comparable to ours.
  Accuracy is not compared here.

## Next Steps (M4)

- Shared-memory transport or zero-copy (intra-process, composable nodes) for
  the 6 MB frames.
- Asynchronous inference with 2 infer requests, as in Phase 2 pipeline C.
- QoS: best effort and keep last 1 for camera frames.
