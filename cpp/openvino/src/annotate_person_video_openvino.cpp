// Draw OpenVINO person detections on every frame of a video.
//
// Writes an annotated copy of the input video for demos such as the README
// GIF. It is not a benchmark: frames are decoded with OpenCV, detected one at
// a time, and encoded again, so use detect_person_video_openvino for timing.
//
// Detection runs on the full-resolution frame. Frames wider than
// kMaxOutputWidth are then scaled down before the boxes are drawn, so boxes
// and labels stay readable when the video is shown small.

#include "openvino_person_detector.hpp"
#include "person_visualization.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

constexpr int kInputSize = 640;
constexpr float kConfidenceThreshold = 0.25F;
constexpr float kNmsIouThreshold = 0.70F;
constexpr int kMaxDetections = 100;
constexpr const char* kDevice = "GPU";
constexpr int kMaxOutputWidth = 960;

std::filesystem::path default_output_path(const std::filesystem::path& video) {
    return std::filesystem::path{"outputs/yolo11n/videos"} /
           (video.stem().string() + "_openvino_gpu.mp4");
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " VIDEO [OUTPUT_VIDEO] [MODEL]\n";
        return 2;
    }
    const std::filesystem::path video_path = argv[1];
    const std::filesystem::path output_path =
        argc > 2 ? std::filesystem::path{argv[2]}
                 : default_output_path(video_path);
    const std::filesystem::path model_path =
        argc > 3 ? argv[3] : "models/yolo11n/openvino/yolo11n.xml";

    try {
        cv::VideoCapture capture{video_path.string(), cv::CAP_FFMPEG};
        if (!capture.isOpened()) {
            std::cerr << "Error: failed to open video: "
                      << video_path.string() << '\n';
            return 1;
        }
        const double fps = capture.get(cv::CAP_PROP_FPS);
        const cv::Size size{
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_WIDTH)),
            static_cast<int>(capture.get(cv::CAP_PROP_FRAME_HEIGHT))};
        const double scale =
            std::min(1.0, static_cast<double>(kMaxOutputWidth) / size.width);
        const cv::Size output_size{
            static_cast<int>(size.width * scale) / 2 * 2,
            static_cast<int>(size.height * scale) / 2 * 2};

        if (!output_path.parent_path().empty()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        cv::VideoWriter writer{
            output_path.string(), cv::CAP_FFMPEG,
            cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, output_size};
        if (!writer.isOpened()) {
            std::cerr << "Error: failed to create video: "
                      << output_path.string() << '\n';
            return 1;
        }

        OpenVinoPersonDetector detector{
            model_path.string(),
            kDevice,
            kInputSize,
            kConfidenceThreshold,
            kNmsIouThreshold,
            kMaxDetections};

        cv::Mat frame;
        cv::Mat output;
        std::size_t frames = 0;
        std::size_t detections = 0;
        while (capture.read(frame)) {
            const OpenVinoDetectionResult result = detector.detect(frame);
            if (output_size == size) {
                output = frame;
            } else {
                cv::resize(frame, output, output_size, 0, 0, cv::INTER_AREA);
            }
            const double scale_x =
                static_cast<double>(output_size.width) / size.width;
            const double scale_y =
                static_cast<double>(output_size.height) / size.height;
            for (const OpenVinoDetection& detection : result.detections) {
                const cv::Rect2d box{
                    detection.box.x * scale_x, detection.box.y * scale_y,
                    detection.box.width * scale_x,
                    detection.box.height * scale_y};
                draw_person_detection(output, box, detection.confidence);
            }
            writer.write(output);
            ++frames;
            detections += result.detections.size();
        }
        if (frames == 0) {
            std::cerr << "Error: no frames decoded from: "
                      << video_path.string() << '\n';
            return 1;
        }

        std::cout << "Video: " << video_path.string() << " (" << size.width
                  << 'x' << size.height << " @ " << std::fixed
                  << std::setprecision(2) << fps << " fps)\n";
        std::cout << "Model: " << model_path.string() << '\n';
        std::cout << "Device: " << kDevice << '\n';
        std::cout << "Confidence threshold: " << kConfidenceThreshold << '\n';
        std::cout << "Output size: " << output_size.width << 'x'
                  << output_size.height << '\n';
        std::cout << "Frames: " << frames << ", detections: " << detections
                  << '\n';
        std::cout << "Saved: " << output_path.string() << '\n';
    } catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
