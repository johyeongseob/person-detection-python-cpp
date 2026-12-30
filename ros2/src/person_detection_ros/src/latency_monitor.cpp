// Records when each result of a detector arrives, for the ROS 2 benchmark.
//
// It subscribes to any message type whose first field is std_msgs/Header
// (sensor_msgs/Image, vision_msgs/Detection2DArray, yolo_msgs/YoloFrame, ...)
// without deserializing it: header.stamp is read straight from the serialized
// CDR bytes. So the same node measures every detector, and a 6 MB image in the
// message costs the monitor no more than receiving it.
//
// For each message it saves (header.stamp, receive time). The analysis script
// pairs these stamps with the publisher's record to compute throughput,
// latency and missed frames. The message type and the reliability are taken
// from the publisher of the topic, so a reliable publisher gets a reliable
// subscription.
//
// It stops after `expected` messages, after `idle_timeout_s` without a message
// once the first one arrived, or on Ctrl+C, then writes `output` as JSON.
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialized_message.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

// A serialized ROS 2 message starts with a 4-byte CDR encapsulation header,
// then the fields in order. std_msgs/Header begins with
// builtin_interfaces/Time: int32 sec, uint32 nanosec (little endian on x86).
constexpr size_t kEncapsulationBytes = 4;

bool read_stamp_ns(const rclcpp::SerializedMessage & message, int64_t & stamp_ns)
{
    const auto & buffer = message.get_rcl_serialized_message();
    if (buffer.buffer_length < kEncapsulationBytes + 8) {
        return false;
    }
    int32_t sec = 0;
    uint32_t nanosec = 0;
    std::memcpy(&sec, buffer.buffer + kEncapsulationBytes, sizeof(sec));
    std::memcpy(&nanosec, buffer.buffer + kEncapsulationBytes + 4, sizeof(nanosec));
    stamp_ns = static_cast<int64_t>(sec) * 1000000000LL + nanosec;
    return true;
}

class LatencyMonitor : public rclcpp::Node {
public:
    LatencyMonitor()
        : Node("latency_monitor"),
          topic_(declare_parameter<std::string>("topic", "")),
          output_(declare_parameter<std::string>("output", "")),
          expected_(declare_parameter<int>("expected", -1)),
          idle_timeout_s_(declare_parameter<double>("idle_timeout_s", 3.0)),
          queue_depth_(declare_parameter<int>("queue_depth", 10))
    {
    }

    int run()
    {
        if (topic_.empty() || output_.empty()) {
            RCLCPP_ERROR(get_logger(), "Set both parameters: -p topic:=NAME -p output:=PATH");
            return 1;
        }

        std::string type;
        rclcpp::QoS qos(queue_depth_);
        if (!wait_for_publisher(type, qos)) {
            return 1;
        }

        auto subscription = create_generic_subscription(
            topic_, type, qos,
            [this](std::shared_ptr<const rclcpp::SerializedMessage> message) {
                const int64_t received_ns = now().nanoseconds();
                int64_t stamp_ns = 0;
                if (read_stamp_ns(*message, stamp_ns)) {
                    stamps_ns_.push_back(stamp_ns);
                    received_ns_.push_back(received_ns);
                    bytes_ = message->size();
                }
                last_message_ = SteadyClock::now();
            });
        RCLCPP_INFO(
            get_logger(), "Subscribed to %s (%s, %s)", topic_.c_str(), type.c_str(),
            qos.reliability() == rclcpp::ReliabilityPolicy::Reliable ? "reliable" : "best effort");

        rclcpp::executors::SingleThreadedExecutor executor;
        executor.add_node(shared_from_this());
        const auto idle_timeout = std::chrono::duration<double>(idle_timeout_s_);
        while (rclcpp::ok()) {
            executor.spin_once(std::chrono::milliseconds(100));
            if (expected_ > 0 && static_cast<int>(stamps_ns_.size()) >= expected_) {
                break;
            }
            if (!stamps_ns_.empty() && SteadyClock::now() - last_message_ > idle_timeout) {
                break;
            }
        }
        executor.remove_node(shared_from_this());

        RCLCPP_INFO(
            get_logger(), "Received %zu messages (%.2f MB each)", stamps_ns_.size(), bytes_ / 1e6);
        return write_output(type, qos) ? 0 : 1;
    }

private:
    // Waits until the topic has a publisher, then copies its type and reliability.
    bool wait_for_publisher(std::string & type, rclcpp::QoS & qos)
    {
        auto last_log = SteadyClock::now() - std::chrono::seconds(10);
        while (rclcpp::ok()) {
            const auto publishers = get_publishers_info_by_topic(topic_);
            if (!publishers.empty()) {
                type = publishers.front().topic_type();
                const auto reliability = publishers.front().qos_profile().reliability();
                if (reliability == rclcpp::ReliabilityPolicy::BestEffort) {
                    qos.best_effort();
                } else {
                    qos.reliable();
                }
                return true;
            }
            if (SteadyClock::now() - last_log >= std::chrono::seconds(5)) {
                RCLCPP_INFO(get_logger(), "Waiting for a publisher on %s", topic_.c_str());
                last_log = SteadyClock::now();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    }

    bool write_output(const std::string & type, const rclcpp::QoS & qos) const
    {
        const std::filesystem::path path(output_);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream file(path);
        if (!file) {
            RCLCPP_ERROR(get_logger(), "Could not write output: %s", output_.c_str());
            return false;
        }
        file << "{\n"
             << "  \"topic\": \"" << topic_ << "\",\n"
             << "  \"type\": \"" << type << "\",\n"
             << "  \"reliable\": "
             << (qos.reliability() == rclcpp::ReliabilityPolicy::Reliable ? "true" : "false")
             << ",\n"
             << "  \"queue_depth\": " << queue_depth_ << ",\n"
             << "  \"message_bytes\": " << bytes_ << ",\n"
             << "  \"messages\": " << stamps_ns_.size() << ",\n"
             << "  \"stamps_ns\": [";
        for (size_t i = 0; i < stamps_ns_.size(); ++i) {
            file << (i == 0 ? "" : ", ") << stamps_ns_[i];
        }
        file << "],\n  \"received_ns\": [";
        for (size_t i = 0; i < received_ns_.size(); ++i) {
            file << (i == 0 ? "" : ", ") << received_ns_[i];
        }
        file << "]\n}\n";
        RCLCPP_INFO(get_logger(), "Saved: %s", output_.c_str());
        return true;
    }

    std::string topic_;
    std::string output_;
    int expected_;
    double idle_timeout_s_;
    int queue_depth_;
    std::vector<int64_t> stamps_ns_;
    std::vector<int64_t> received_ns_;
    size_t bytes_ = 0;
    SteadyClock::time_point last_message_ = SteadyClock::now();
};

}  // namespace

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    {
        auto node = std::make_shared<LatencyMonitor>();
        result = node->run();
    }
    rclcpp::shutdown();
    return result;
}
