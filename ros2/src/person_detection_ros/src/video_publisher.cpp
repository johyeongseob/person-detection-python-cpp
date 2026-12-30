// Publishes the frames of a video file as sensor_msgs/Image (bgr8), once.
//
// It is the camera of the ROS 2 benchmark: every detector under test receives
// the same frames, timed the same way.
//
// - header.stamp is set right after a frame is decoded, so latency measured
//   from it starts "from reading a frame", as in Phase 2.
// - rate > 0 paces the frames like a camera (30 = 30 fps); rate 0 publishes
//   as fast as decoding allows, to find the throughput limit.
// - Publishing starts once min_subscribers subscribers are connected, so no
//   frame is lost before the detector and the monitor are ready.
// - With record set, the stamps of all published frames are saved as JSON, so
//   the monitor can count the frames that never produced a result.
//
// Example (one command):
//   ros2 run person_detection_ros video_publisher --ros-args
//     -p video:=datasets/videos/mot17/MOT17-04_1080p.mp4 -p rate:=30.0
//     -p record:=outputs/ros2/publisher.json
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

class VideoPublisher : public rclcpp::Node {
public:
    VideoPublisher()
        : Node("video_publisher"),
          video_(declare_parameter<std::string>("video", "")),
          rate_(declare_parameter<double>("rate", 30.0)),
          max_frames_(declare_parameter<int>("max_frames", -1)),
          warmup_frames_(declare_parameter<int>("warmup_frames", 10)),
          min_subscribers_(declare_parameter<int>("min_subscribers", 1)),
          queue_depth_(declare_parameter<int>("queue_depth", 10)),
          linger_s_(declare_parameter<double>("linger_s", 2.0)),
          frame_id_(declare_parameter<std::string>("frame_id", "camera")),
          record_(declare_parameter<std::string>("record", "")),
          publisher_(create_publisher<sensor_msgs::msg::Image>(
              "/camera/image_raw", rclcpp::QoS(queue_depth_).reliable()))
    {
    }

    int run()
    {
        if (video_.empty()) {
            RCLCPP_ERROR(get_logger(), "Set the video parameter: -p video:=PATH");
            return 1;
        }

        cv::VideoCapture capture(video_);
        if (!capture.isOpened()) {
            RCLCPP_ERROR(get_logger(), "Could not open video: %s", video_.c_str());
            return 1;
        }
        RCLCPP_INFO(
            get_logger(), "Video: %s (%dx%d, %.2f fps, %d frames)", video_.c_str(),
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH)),
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT)),
            capture.get(cv::CAP_PROP_FPS),
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_COUNT)));

        if (!wait_for_subscribers()) {
            return 1;
        }

        const bool paced = rate_ > 0.0;
        const auto period = paced
            ? std::chrono::duration_cast<SteadyClock::duration>(
                  std::chrono::duration<double>(1.0 / rate_))
            : SteadyClock::duration::zero();
        RCLCPP_INFO(
            get_logger(), "Publishing on %s at %s", publisher_->get_topic_name(),
            paced ? (std::to_string(rate_) + " fps").c_str() : "the maximum rate");

        cv::Mat frame;
        double decode_ms_total = 0.0;
        const auto start = SteadyClock::now();
        const int64_t start_ns = now().nanoseconds();

        while (rclcpp::ok() && (max_frames_ < 0 || static_cast<int>(stamps_ns_.size()) < max_frames_)) {
            const auto decode_start = SteadyClock::now();
            if (!capture.read(frame) || frame.empty()) {
                break;
            }
            const auto decoded = SteadyClock::now();
            decode_ms_total +=
                std::chrono::duration<double, std::milli>(decoded - decode_start).count();

            auto message = std::make_unique<sensor_msgs::msg::Image>();
            message->header.stamp = now();
            message->header.frame_id = frame_id_;
            message->height = static_cast<uint32_t>(frame.rows);
            message->width = static_cast<uint32_t>(frame.cols);
            message->encoding = "bgr8";
            message->is_bigendian = 0;
            message->step = static_cast<uint32_t>(frame.cols * frame.elemSize());
            if (!frame.isContinuous()) {
                frame = frame.clone();
            }
            message->data.assign(frame.datastart, frame.dataend);

            stamps_ns_.push_back(rclcpp::Time(message->header.stamp).nanoseconds());
            publisher_->publish(std::move(message));

            if (paced) {
                std::this_thread::sleep_until(start + period * static_cast<int64_t>(stamps_ns_.size()));
            }
        }

        const double elapsed_s =
            std::chrono::duration<double>(SteadyClock::now() - start).count();
        const auto published = stamps_ns_.size();
        RCLCPP_INFO(
            get_logger(), "Published %zu frames in %.2f s (%.1f fps), decode %.2f ms per frame",
            published, elapsed_s, published / elapsed_s,
            published > 0 ? decode_ms_total / published : 0.0);

        if (!record_.empty() && !write_record(start_ns, elapsed_s, decode_ms_total)) {
            return 1;
        }

        // Keep the publisher alive for a moment so that reliable subscribers
        // receive the last frames before it disappears.
        std::this_thread::sleep_for(std::chrono::duration<double>(linger_s_));
        return 0;
    }

private:
    bool wait_for_subscribers()
    {
        const auto topic = publisher_->get_topic_name();
        auto last_log = SteadyClock::now() - std::chrono::seconds(10);
        while (rclcpp::ok() &&
               static_cast<int>(publisher_->get_subscription_count()) < min_subscribers_) {
            if (SteadyClock::now() - last_log >= std::chrono::seconds(5)) {
                RCLCPP_INFO(
                    get_logger(), "Waiting for %d subscriber(s) on %s (connected: %zu)",
                    min_subscribers_, topic, publisher_->get_subscription_count());
                last_log = SteadyClock::now();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!rclcpp::ok()) {
            return false;
        }
        if (min_subscribers_ > 0) {
            // Let the new subscribers finish matching before the first frame.
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        return true;
    }

    bool write_record(int64_t start_ns, double elapsed_s, double decode_ms_total) const
    {
        const std::filesystem::path path(record_);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream file(path);
        if (!file) {
            RCLCPP_ERROR(get_logger(), "Could not write record: %s", record_.c_str());
            return false;
        }

        const auto published = stamps_ns_.size();
        file << "{\n"
             << "  \"video\": \"" << video_ << "\",\n"
             << "  \"topic\": \"" << publisher_->get_topic_name() << "\",\n"
             << "  \"rate\": " << rate_ << ",\n"
             << "  \"queue_depth\": " << queue_depth_ << ",\n"
             << "  \"warmup_frames\": " << warmup_frames_ << ",\n"
             << "  \"frames_published\": " << published << ",\n"
             << "  \"elapsed_s\": " << elapsed_s << ",\n"
             << "  \"decode_ms_mean\": "
             << (published > 0 ? decode_ms_total / published : 0.0) << ",\n"
             << "  \"start_ns\": " << start_ns << ",\n"
             << "  \"stamps_ns\": [";
        for (size_t i = 0; i < published; ++i) {
            file << (i == 0 ? "" : ", ") << stamps_ns_[i];
        }
        file << "]\n}\n";
        RCLCPP_INFO(get_logger(), "Saved record: %s", record_.c_str());
        return true;
    }

    std::string video_;
    double rate_;
    int max_frames_;
    int warmup_frames_;
    int min_subscribers_;
    int queue_depth_;
    double linger_s_;
    std::string frame_id_;
    std::string record_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr publisher_;
    std::vector<int64_t> stamps_ns_;
};

}  // namespace

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    {
        auto node = std::make_shared<VideoPublisher>();
        result = node->run();
    }
    rclcpp::shutdown();
    return result;
}
