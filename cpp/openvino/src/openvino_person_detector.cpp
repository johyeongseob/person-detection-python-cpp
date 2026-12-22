#include "openvino_person_detector.hpp"

#include <openvino/openvino.hpp>
#include <opencv2/dnn/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kPersonClassId = 0;
constexpr int kCocoClassCount = 80;
constexpr int kBoxValueCount = 4;
constexpr int kFeatureCount = kBoxValueCount + kCocoClassCount;

// Where the resized image sits inside the square model input.
struct LetterboxGeometry {
    float scale;
    int left_padding;
    int top_padding;
    cv::Size resized_size;

    bool operator==(const LetterboxGeometry& other) const {
        return scale == other.scale && left_padding == other.left_padding &&
               top_padding == other.top_padding &&
               resized_size == other.resized_size;
    }
};

LetterboxGeometry letterbox_geometry(const cv::Size& image_size, int input_size) {
    const float scale = std::min(
        static_cast<float>(input_size) / static_cast<float>(image_size.width),
        static_cast<float>(input_size) / static_cast<float>(image_size.height));

    const int resized_width = static_cast<int>(
        std::round(static_cast<float>(image_size.width) * scale));
    const int resized_height = static_cast<int>(
        std::round(static_cast<float>(image_size.height) * scale));

    const float horizontal_padding =
        static_cast<float>(input_size - resized_width) / 2.0F;
    const float vertical_padding =
        static_cast<float>(input_size - resized_height) / 2.0F;
    const int left = static_cast<int>(std::round(horizontal_padding - 0.1F));
    const int top = static_cast<int>(std::round(vertical_padding - 0.1F));

    return {scale, left, top, cv::Size(resized_width, resized_height)};
}

cv::Rect2d restore_box(
    float center_x,
    float center_y,
    float width,
    float height,
    const LetterboxGeometry& letterboxed,
    const cv::Size& original_size) {
    float left = (center_x - width / 2.0F - letterboxed.left_padding) /
                 letterboxed.scale;
    float top = (center_y - height / 2.0F - letterboxed.top_padding) /
                letterboxed.scale;
    float right = (center_x + width / 2.0F - letterboxed.left_padding) /
                  letterboxed.scale;
    float bottom = (center_y + height / 2.0F - letterboxed.top_padding) /
                   letterboxed.scale;

    left = std::clamp(left, 0.0F, static_cast<float>(original_size.width));
    top = std::clamp(top, 0.0F, static_cast<float>(original_size.height));
    right = std::clamp(right, 0.0F, static_cast<float>(original_size.width));
    bottom = std::clamp(bottom, 0.0F, static_cast<float>(original_size.height));

    return {
        static_cast<double>(left),
        static_cast<double>(top),
        static_cast<double>(std::max(0.0F, right - left)),
        static_cast<double>(std::max(0.0F, bottom - top))};
}

}  // namespace

class OpenVinoPersonDetector::Implementation {
public:
    Implementation(
        const std::string& model_path,
        const std::string& device,
        int input_size,
        float confidence_threshold,
        float nms_iou_threshold,
        int max_detections)
        : input_size_{input_size},
          confidence_threshold_{confidence_threshold},
          nms_iou_threshold_{nms_iou_threshold},
          max_detections_{max_detections} {
        const std::shared_ptr<ov::Model> model = core_.read_model(model_path);

        const ov::Shape expected_input_shape{
            1,
            3,
            static_cast<std::size_t>(input_size_),
            static_cast<std::size_t>(input_size_)};
        if (model->input().get_shape() != expected_input_shape) {
            throw std::runtime_error(
                "The model input shape does not match the configured size.");
        }
        if (model->input().get_element_type() != ov::element::f32) {
            throw std::runtime_error("The model input type must be FP32.");
        }

        compiled_model_ = core_.compile_model(model, device);
        infer_request_ = compiled_model_.create_infer_request();

        // Reusable preprocessing buffers. The three float planes are views of
        // the infer request's input tensor, so no copy is needed before
        // inference.
        canvas_.create(input_size_, input_size_, CV_8UC3);
        bgr_channels_.resize(3);
        for (cv::Mat& channel : bgr_channels_) {
            channel = cv::Mat(input_size_, input_size_, CV_8UC1);
        }
        ov::Tensor input_tensor = infer_request_.get_input_tensor();
        float* input_data = input_tensor.data<float>();
        const std::size_t plane_size =
            static_cast<std::size_t>(input_size_) *
            static_cast<std::size_t>(input_size_);
        for (int channel = 0; channel < 3; ++channel) {
            input_planes_[channel] = cv::Mat(
                input_size_,
                input_size_,
                CV_32FC1,
                input_data + static_cast<std::size_t>(channel) * plane_size);
        }
    }

    OpenVinoDetectionResult detect(const cv::Mat& image) {
        if (image.empty()) {
            throw std::invalid_argument("The input image is empty.");
        }

        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point start,
                                   Clock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - start)
                .count();
        };

        // Every buffer below is allocated once and reused for each frame.
        // Allocating them per frame made glibc return the memory to the OS
        // and fault it back in, about 1,800 page faults per frame.
        const auto preprocess_start = Clock::now();
        const LetterboxGeometry letterboxed =
            letterbox_geometry(image.size(), input_size_);
        if (!(letterboxed == geometry_)) {
            // Padding only changes when the input size changes.
            canvas_.setTo(cv::Scalar(114, 114, 114));
            geometry_ = letterboxed;
        }
        cv::Mat resized_region = canvas_(cv::Rect(
            cv::Point(letterboxed.left_padding, letterboxed.top_padding),
            letterboxed.resized_size));
        cv::resize(
            image,
            resized_region,
            letterboxed.resized_size,
            0.0,
            0.0,
            cv::INTER_LINEAR);

        // BGR HWC uint8 -> RGB CHW float in [0, 1], written straight into
        // the infer request's own input tensor.
        cv::split(canvas_, bgr_channels_);
        for (int channel = 0; channel < 3; ++channel) {
            bgr_channels_[2 - channel].convertTo(
                input_planes_[channel], CV_32F, 1.0 / 255.0);
        }

        const auto inference_start = Clock::now();
        infer_request_.infer();
        const auto inference_end = Clock::now();
        const double preprocess_ms =
            elapsed_ms(preprocess_start, inference_start);
        const double inference_ms =
            elapsed_ms(inference_start, inference_end);

        const ov::Tensor output_tensor = infer_request_.get_output_tensor();
        const ov::Shape& output_shape = output_tensor.get_shape();
        if (output_tensor.get_element_type() != ov::element::f32 ||
            output_shape.size() != 3 || output_shape[0] != 1 ||
            output_shape[1] != kFeatureCount) {
            throw std::runtime_error("Unexpected YOLO11 output tensor.");
        }

        const std::size_t candidate_count = output_shape[2];
        const float* output = output_tensor.data<const float>();

        std::vector<cv::Rect2d>& boxes = boxes_;
        std::vector<float>& confidences = confidences_;
        boxes.clear();
        confidences.clear();
        boxes.reserve(candidate_count);
        confidences.reserve(candidate_count);

        for (std::size_t candidate = 0; candidate < candidate_count;
             ++candidate) {
            int predicted_class = 0;
            float confidence =
                output[kBoxValueCount * candidate_count + candidate];
            for (int class_id = 1; class_id < kCocoClassCount; ++class_id) {
                const float class_score =
                    output[(kBoxValueCount + class_id) * candidate_count +
                           candidate];
                if (class_score > confidence) {
                    confidence = class_score;
                    predicted_class = class_id;
                }
            }
            if (predicted_class != kPersonClassId ||
                confidence < confidence_threshold_) {
                continue;
            }

            const float center_x = output[candidate];
            const float center_y = output[candidate_count + candidate];
            const float width = output[2 * candidate_count + candidate];
            const float height = output[3 * candidate_count + candidate];
            cv::Rect2d box = restore_box(
                center_x,
                center_y,
                width,
                height,
                letterboxed,
                image.size());
            if (box.area() <= 0) {
                continue;
            }

            boxes.push_back(box);
            confidences.push_back(confidence);
        }

        std::vector<int>& retained_indices = retained_indices_;
        retained_indices.clear();
        cv::dnn::NMSBoxes(
            boxes,
            confidences,
            confidence_threshold_,
            nms_iou_threshold_,
            retained_indices,
            1.0F,
            0);

        if (retained_indices.size() >
            static_cast<std::size_t>(max_detections_)) {
            retained_indices.resize(
                static_cast<std::size_t>(max_detections_));
        }

        std::vector<OpenVinoDetection> detections;
        detections.reserve(retained_indices.size());
        for (const int index : retained_indices) {
            detections.push_back(
                {kPersonClassId, confidences[index], boxes[index]});
        }

        const double postprocess_ms = elapsed_ms(inference_end, Clock::now());
        return {
            std::move(detections), inference_ms, preprocess_ms, postprocess_ms};
    }

private:
    // Buffers reused across frames (see detect()).
    cv::Mat canvas_;
    LetterboxGeometry geometry_{0.0F, -1, -1, cv::Size()};
    std::vector<cv::Mat> bgr_channels_;
    cv::Mat input_planes_[3];
    std::vector<cv::Rect2d> boxes_;
    std::vector<float> confidences_;
    std::vector<int> retained_indices_;

    ov::Core core_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest infer_request_;
    int input_size_;
    float confidence_threshold_;
    float nms_iou_threshold_;
    int max_detections_;
};

OpenVinoPersonDetector::OpenVinoPersonDetector(
    const std::string& model_path,
    const std::string& device,
    int input_size,
    float confidence_threshold,
    float nms_iou_threshold,
    int max_detections)
    : implementation_{std::make_unique<Implementation>(
          model_path,
          device,
          input_size,
          confidence_threshold,
          nms_iou_threshold,
          max_detections)} {}

OpenVinoPersonDetector::~OpenVinoPersonDetector() = default;
OpenVinoPersonDetector::OpenVinoPersonDetector(
    OpenVinoPersonDetector&&) noexcept = default;
OpenVinoPersonDetector& OpenVinoPersonDetector::operator=(
    OpenVinoPersonDetector&&) noexcept = default;

OpenVinoDetectionResult OpenVinoPersonDetector::detect(const cv::Mat& image) {
    return implementation_->detect(image);
}
