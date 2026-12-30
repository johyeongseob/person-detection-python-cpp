// Person detection as a ROS 2 node, with this repository's OpenVINO detector.
//
// Subscribes to sensor_msgs/Image (bgr8) and publishes the person detections
// of each frame as vision_msgs/Detection2DArray on ~/detections
// (/person_detector/detections). The result keeps the input header, so
// header.stamp still tells when the frame was decoded.
//
// The detector is the same OpenVinoPersonDetector as in the Phase 1 and 2
// programs (cpp/openvino/), built into this package: letterbox to 640x640,
// OpenVINO inference, person-only postprocessing with NMS. This first version
// runs it synchronously in the subscription callback, like Phase 2 pipeline A:
// one frame at a time, on one infer request.
//
// Example (one command):
//   ros2 run person_detection_ros person_detector --ros-args
//     -p model:=models/yolo11n/openvino/yolo11n.xml -p device:=GPU
#include "openvino_person_detector.hpp"

#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace {

using SteadyClock = std::chrono::steady_clock;

class PersonDetectorNode : public rclcpp::Node {
public:
    PersonDetectorNode()
        : Node("person_detector"),
          detector_(
              declare_parameter<std::string>("model", "models/yolo11n/openvino/yolo11n.xml"),
              declare_parameter<std::string>("device", "GPU"),
              static_cast<int>(declare_parameter<int>("input_size", 640)),
              static_cast<float>(declare_parameter<double>("confidence_threshold", 0.25)),
              static_cast<float>(declare_parameter<double>("nms_iou_threshold", 0.70)),
              static_cast<int>(declare_parameter<int>("max_detections", 100)))
    {
        const int depth = static_cast<int>(declare_parameter<int>("queue_depth", 10));
        publisher_ = create_publisher<vision_msgs::msg::Detection2DArray>(
            "~/detections", rclcpp::QoS(depth).reliable());
        subscription_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", rclcpp::QoS(depth).reliable(),
            [this](sensor_msgs::msg::Image::ConstSharedPtr message) { on_image(*message); });
        RCLCPP_INFO(
            get_logger(), "Detector ready on %s (%s), publishing on %s",
            get_parameter("device").as_string().c_str(), detector_.performance_mode().c_str(),
            publisher_->get_topic_name());
    }

private:
    void on_image(const sensor_msgs::msg::Image & image)
    {
        if (image.encoding != "bgr8") {
            RCLCPP_WARN_ONCE(
                get_logger(), "Skipping images with encoding %s; expected bgr8",
                image.encoding.c_str());
            return;
        }

        // Wrap the message data without copying it; the detector reads it once.
        const cv::Mat frame(
            static_cast<int>(image.height), static_cast<int>(image.width), CV_8UC3,
            const_cast<uint8_t *>(image.data.data()), image.step);
        const auto result = detector_.detect(frame);

        auto detections = std::make_unique<vision_msgs::msg::Detection2DArray>();
        detections->header = image.header;
        detections->detections.reserve(result.detections.size());
        for (const auto & detection : result.detections) {
            vision_msgs::msg::Detection2D item;
            item.header = image.header;
            item.bbox.center.position.x = detection.box.x + detection.box.width / 2.0;
            item.bbox.center.position.y = detection.box.y + detection.box.height / 2.0;
            item.bbox.size_x = detection.box.width;
            item.bbox.size_y = detection.box.height;
            vision_msgs::msg::ObjectHypothesisWithPose hypothesis;
            hypothesis.hypothesis.class_id = "person";
            hypothesis.hypothesis.score = detection.confidence;
            item.results.push_back(hypothesis);
            detections->detections.push_back(std::move(item));
        }
        publisher_->publish(std::move(detections));

        log_stats(result);
    }

    // Prints the mean stage times every 5 seconds while frames arrive.
    void log_stats(const OpenVinoDetectionResult & result)
    {
        ++frames_;
        preprocess_ms_ += result.preprocess_ms;
        inference_ms_ += result.inference_ms;
        postprocess_ms_ += result.postprocess_ms;
        persons_ += result.detections.size();
        const auto now = SteadyClock::now();
        if (now - last_log_ < std::chrono::seconds(5)) {
            return;
        }
        RCLCPP_INFO(
            get_logger(),
            "%zu frames: preprocess %.2f ms, inference %.2f ms, postprocess %.2f ms, "
            "%.1f persons per frame",
            frames_, preprocess_ms_ / frames_, inference_ms_ / frames_, postprocess_ms_ / frames_,
            static_cast<double>(persons_) / frames_);
        frames_ = 0;
        persons_ = 0;
        preprocess_ms_ = inference_ms_ = postprocess_ms_ = 0.0;
        last_log_ = now;
    }

    OpenVinoPersonDetector detector_;
    rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr publisher_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
    size_t frames_ = 0;
    size_t persons_ = 0;
    double preprocess_ms_ = 0.0;
    double inference_ms_ = 0.0;
    double postprocess_ms_ = 0.0;
    SteadyClock::time_point last_log_ = SteadyClock::now();
};

}  // namespace

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PersonDetectorNode>());
    rclcpp::shutdown();
    return 0;
}
