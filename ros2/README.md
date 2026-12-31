# ROS 2 Nodes

This directory is the ROS 2 workspace of Phase 3: the person detector as a
ROS 2 node, and the tools that benchmark it against the OpenVINO YOLOv8 node
of Intel's Robotics AI Suite (the "OEP node"). Measurements and results are in
[`docs/phase3-ros2.md`](../docs/phase3-ros2.md).

## Environment

- WSL 2, **Ubuntu 24.04**, Intel Arc B390 integrated GPU, set up as in
  [`cpp/openvino/README.md`](../cpp/openvino/README.md#environment)
- ROS 2 Jazzy
- OpenVINO 2026.5.0 in `/opt/intel/openvino`, the same as the Phase 2 programs
- OpenCV 4.6.0 from Ubuntu (`libopencv-dev`)
- The YOLO11n OpenVINO IR and the MOT17-04 videos, prepared as in
  [`docs/setup.md`](../docs/setup.md)

## Install ROS 2 Jazzy

These steps follow the
[ROS 2 Jazzy installation guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html).
Enable the Ubuntu universe repository, then add the ROS 2 apt source with the
`ros2-apt-source` package:

```bash
sudo apt install software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
export ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
```

Install ROS 2, the build tools, and `vision_msgs` (the detection message this
node publishes):

```bash
sudo apt install ros-jazzy-desktop ros-dev-tools ros-jazzy-vision-msgs
```

The download is about 470 MB. `ros-jazzy-desktop` includes rviz2 and rqt, which
run through WSLg. `ros-jazzy-ros-base` is enough for the benchmark alone.

The ROS 2 guide also runs `sudo apt upgrade`. This setup skips it, so the
Intel GPU compute runtime stays at the version every phase was measured with.

Check the installation in two terminals:

```bash
source /opt/ros/jazzy/setup.bash
ros2 run demo_nodes_cpp talker      # terminal 1
ros2 run demo_nodes_cpp listener    # terminal 2: prints "I heard: [Hello World: N]"
```

## Install the OEP Node (optional)

Only `--detector oep` of the benchmark needs it. The node is the
`ros-jazzy-openvino-yolov8` package from Intel's AMR apt repository, which
also needs the OpenVINO apt repository:

```bash
wget -O- https://amrdocs.intel.com/repos/gpg-keys/GPG-PUB-KEY-INTEL-AMR.gpg | sudo tee /usr/share/keyrings/amr-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/amr-archive-keyring.gpg] https://amrdocs.intel.com/repos/noble amr main" | sudo tee /etc/apt/sources.list.d/amr.list
echo -e "Package: *\nPin: origin amrdocs.intel.com\nPin-Priority: 100" | sudo tee /etc/apt/preferences.d/amr
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor | sudo tee /usr/share/keyrings/openvino-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/openvino-archive-keyring.gpg] https://apt.repos.intel.com/openvino ubuntu24 main" | sudo tee /etc/apt/sources.list.d/intel-openvino.list
sudo apt update
sudo apt install ros-jazzy-openvino-yolov8 ros-jazzy-openvino-yolov8-msgs
```

**Pin-Priority 100, not 1001.** Intel's guide pins the AMR repository at
1001, so apt always takes its builds. The repository also carries newer builds
of Ubuntu packages, so at 1001, or at apt's default 500, apt would replace
Ubuntu packages such as `libpcl-dev` 1.14 with Intel's 1.15.1+oneapi and
change the libv4l packages. At 100, below Ubuntu's 500, apt takes a package
from the AMR repository only when Ubuntu does not have it. Check what apt
would pick before installing:

```bash
apt-cache policy libpcl-dev ros-jazzy-openvino-yolov8
```

The node is installed as `/opt/ros/jazzy/lib/yolo/yolo`. Through
`/etc/ld.so.conf.d/openvino.conf` it loads OpenVINO from
`/opt/intel/openvino` (2026.5.0), the same OpenVINO as this repository's
programs, not the copy that apt installs in `/usr/lib`. Check with:

```bash
ldd /opt/ros/jazzy/lib/yolo/yolo | grep libopenvino.so
```

The OEP node reads its settings from a TOML file.
[`configs/oep_yolov8_benchmark.toml`](configs/oep_yolov8_benchmark.toml) is the
benchmark setting, and
[`configs/oep_yolov8_pipeline.toml`](configs/oep_yolov8_pipeline.toml) the same
with the annotated `video` topic on. Both point to this repository's YOLO11n
IR with an absolute `model_path`; change it to your clone.

## Build

```bash
cd ros2
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
cd ..
```

The package `person_detection_ros` builds three programs:

| Program | Role |
| --- | --- |
| [`video_publisher`](src/person_detection_ros/src/video_publisher.cpp) | Publishes a video's frames on `/camera/image_raw` as bgr8 `sensor_msgs/Image`, at a set rate or as fast as possible |
| [`person_detector`](src/person_detection_ros/src/person_detector_node.cpp) | This repository's OpenVINO detector: frames in, `vision_msgs/Detection2DArray` out on `/person_detector/detections` |
| [`latency_monitor`](src/person_detection_ros/src/latency_monitor.cpp) | Records when each message of a topic arrives, for the benchmark |

The detector is compiled from
[`cpp/openvino/src/openvino_person_detector.cpp`](../cpp/openvino/src/openvino_person_detector.cpp),
the same source as the Phase 1 and 2 programs. CMake finds OpenVINO in
`/opt/intel/openvino` without `setupvars.sh`.

## Run the Detector

Run from the repository root, in two terminals, after sourcing
`/opt/ros/jazzy/setup.bash` and `ros2/install/setup.bash`:

```bash
ros2 run person_detection_ros person_detector --ros-args -p model:=models/yolo11n/openvino/yolo11n.xml -p device:=GPU
ros2 run person_detection_ros video_publisher --ros-args -p video:=datasets/videos/mot17/MOT17-04_1080p.mp4 -p rate:=30.0
```

The detector logs its stage times every 5 seconds. `ros2 topic echo
/person_detector/detections` prints the boxes.

## Benchmark

Run from the repository root after the [build](#build). Each command runs one
setting 3 times and saves a JSON result under `results/yolo11n/ros2/`:

```bash
python3 scripts/benchmark_ros2.py --detector none --rate 30   # R0: no detector
python3 scripts/benchmark_ros2.py --detector oep --rate 30    # OEP node
python3 scripts/benchmark_ros2.py --detector ours --rate 30   # this repository
```

`--rate 0` publishes as fast as possible. The script starts the detector, the
publisher and the monitor itself; see its docstring and
[`docs/phase3-ros2.md`](../docs/phase3-ros2.md#measurement-setup) for what it
measures. Temporary files and the detector log go to `outputs/ros2/`.
