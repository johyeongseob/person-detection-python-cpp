// Stage A video baseline: OpenCV (FFmpeg backend) decodes frames one by one
// and the existing OpenVINO person detector runs on each frame sequentially.
#include "openvino_person_detector.hpp"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kInputSize = 640;
constexpr float kConfidenceThreshold = 0.25F;
constexpr float kNmsIouThreshold = 0.70F;
constexpr int kMaxDetections = 100;
constexpr std::size_t kDefaultWarmupIterations = 10;

struct Options {
    std::filesystem::path video_path;
    std::filesystem::path model_path = "models/yolo11n/openvino/yolo11n.xml";
    std::string device = "GPU";
    std::size_t warmup_iterations = kDefaultWarmupIterations;
};

Options parse_options(int argc, char* argv[]) {
    const std::string usage =
        "Usage: detect_person_video_openvino VIDEO "
        "[--model PATH] [--device CPU|GPU] [--warmup N]";
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--model" && index + 1 < argc) {
            options.model_path = argv[++index];
        } else if (argument == "--device" && index + 1 < argc) {
            options.device = argv[++index];
        } else if (argument == "--warmup" && index + 1 < argc) {
            options.warmup_iterations = std::stoul(argv[++index]);
        } else if (!argument.empty() && argument[0] != '-' &&
                   options.video_path.empty()) {
            options.video_path = argument;
        } else {
            throw std::invalid_argument(usage);
        }
    }
    if (options.video_path.empty()) {
        throw std::invalid_argument(usage);
    }
    return options;
}

cv::VideoCapture open_video(const std::filesystem::path& path) {
    // Pin the FFmpeg backend so the baseline does not silently switch to
    // OpenCV's GStreamer backend; GStreamer input is measured separately.
    cv::VideoCapture capture(path.string(), cv::CAP_FFMPEG);
    if (!capture.isOpened()) {
        throw std::runtime_error("Failed to open video: " + path.string());
    }
    return capture;
}

double percentile(std::vector<double> values, double quantile) {
    if (values.empty()) {
        throw std::invalid_argument("Cannot calculate an empty percentile.");
    }
    std::sort(values.begin(), values.end());
    const double position =
        quantile * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(position);
    const std::size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return values[lower] + (values[upper] - values[lower]) * fraction;
}

double mean(const std::vector<double>& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total / static_cast<double>(values.size());
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const Options options = parse_options(argc, argv);

        OpenVinoPersonDetector detector{
            options.model_path.string(),
            options.device,
            kInputSize,
            kConfidenceThreshold,
            kNmsIouThreshold,
            kMaxDetections};

        // Warm up on the first frame, then reopen so timing starts at frame 0.
        {
            cv::VideoCapture warmup_capture = open_video(options.video_path);
            cv::Mat warmup_frame;
            if (!warmup_capture.read(warmup_frame) || warmup_frame.empty()) {
                throw std::runtime_error("Failed to read the first frame.");
            }
            for (std::size_t iteration = 0;
                 iteration < options.warmup_iterations;
                 ++iteration) {
                static_cast<void>(detector.detect(warmup_frame));
            }
        }

        cv::VideoCapture capture = open_video(options.video_path);
        const int width =
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH));
        const int height =
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT));
        const double source_fps = capture.get(cv::CAP_PROP_FPS);

        std::vector<double> inference_times;
        std::size_t frame_count = 0;
        std::size_t detection_count = 0;
        cv::Mat frame;

        const auto wall_start = std::chrono::steady_clock::now();
        while (capture.read(frame) && !frame.empty()) {
            const OpenVinoDetectionResult result = detector.detect(frame);
            inference_times.push_back(result.inference_ms);
            detection_count += result.detections.size();
            ++frame_count;
        }
        const double wall_time_seconds =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start)
                .count();

        if (frame_count == 0) {
            throw std::runtime_error("No frames were decoded.");
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "Video: " << options.video_path.string() << '\n'
                  << "Resolution: " << width << 'x' << height << " @ "
                  << source_fps << " fps\n"
                  << "Decoder: OpenCV " << capture.getBackendName() << '\n'
                  << "Model: " << options.model_path.string() << '\n'
                  << "Runtime: OpenVINO C++\n"
                  << "Device: " << options.device << '\n'
                  << "Warm-up iterations: " << options.warmup_iterations
                  << '\n'
                  << "Confidence threshold: " << kConfidenceThreshold << '\n'
                  << "Frames: " << frame_count << '\n'
                  << "Persons per frame: "
                  << static_cast<double>(detection_count) /
                         static_cast<double>(frame_count)
                  << '\n'
                  << "Wall time: " << wall_time_seconds << " s\n"
                  << "Throughput: "
                  << static_cast<double>(frame_count) / wall_time_seconds
                  << " fps\n"
                  << "Mean model inference: " << mean(inference_times)
                  << " ms\n"
                  << "P50 model inference:  "
                  << percentile(inference_times, 0.50) << " ms\n"
                  << "P95 model inference:  "
                  << percentile(inference_times, 0.95) << " ms\n";
    } catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
