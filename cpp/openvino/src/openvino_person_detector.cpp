#include "openvino_person_detector.hpp"

#include <openvino/openvino.hpp>
#include <opencv2/dnn/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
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
        int max_detections,
        int infer_requests,
        const std::string& performance_hint)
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

        if (performance_hint.empty()) {
            compiled_model_ = core_.compile_model(model, device);
        } else if (performance_hint == "LATENCY") {
            compiled_model_ = core_.compile_model(
                model,
                device,
                ov::hint::performance_mode(
                    ov::hint::PerformanceMode::LATENCY));
        } else if (performance_hint == "THROUGHPUT") {
            compiled_model_ = core_.compile_model(
                model,
                device,
                ov::hint::performance_mode(
                    ov::hint::PerformanceMode::THROUGHPUT));
        } else {
            throw std::invalid_argument(
                "Unknown performance hint: " + performance_hint);
        }

        std::size_t request_count =
            infer_requests > 0 ? static_cast<std::size_t>(infer_requests) : 0;
        if (request_count == 0) {
            request_count = compiled_model_.get_property(
                ov::optimal_number_of_infer_requests);
        }
        slots_.resize(request_count);
        for (Slot& slot : slots_) {
            setup_slot(slot);
        }
    }

    OpenVinoDetectionResult detect(const cv::Mat& image) {
        Slot& slot = slots_.at(0);
        if (slot.busy) {
            throw std::logic_error("Infer request 0 is still running.");
        }
        const auto preprocess_start = Clock::now();
        preprocess(slot, image);
        const auto inference_start = Clock::now();
        slot.request.infer();
        const auto inference_end = Clock::now();
        std::vector<OpenVinoDetection> detections = postprocess(slot);
        return {
            std::move(detections),
            elapsed_ms(inference_start, inference_end),
            elapsed_ms(preprocess_start, inference_start),
            elapsed_ms(inference_end, Clock::now())};
    }

    void start(std::size_t index, const cv::Mat& image) {
        Slot& slot = slots_.at(index);
        if (slot.busy) {
            throw std::logic_error("The infer request is still running.");
        }
        const auto preprocess_start = Clock::now();
        preprocess(slot, image);
        slot.inference_start = Clock::now();
        slot.preprocess_ms =
            elapsed_ms(preprocess_start, slot.inference_start);
        slot.request.start_async();
        slot.busy = true;
    }

    OpenVinoDetectionResult finish(std::size_t index) {
        Slot& slot = slots_.at(index);
        if (!slot.busy) {
            throw std::logic_error("The infer request was not started.");
        }
        slot.request.wait();
        slot.busy = false;
        const auto inference_end = Clock::now();
        std::vector<OpenVinoDetection> detections = postprocess(slot);
        return {
            std::move(detections),
            elapsed_ms(slot.inference_start, inference_end),
            slot.preprocess_ms,
            elapsed_ms(inference_end, Clock::now())};
    }

    bool ready(std::size_t index) {
        Slot& slot = slots_.at(index);
        if (!slot.busy) {
            throw std::logic_error("The infer request was not started.");
        }
        return slot.request.wait_for(std::chrono::milliseconds(0));
    }

    std::size_t request_count() const {
        return slots_.size();
    }

    std::string performance_mode() const {
        std::ostringstream text;
        text << compiled_model_.get_property(ov::hint::performance_mode);
        return text.str();
    }

private:
    using Clock = std::chrono::steady_clock;

    // One infer request and the preprocessing buffers it owns. Every buffer
    // is allocated once and reused for each frame: allocating them per frame
    // made glibc return the memory to the OS and fault it back in, about
    // 1,800 page faults per frame.
    struct Slot {
        ov::InferRequest request;
        cv::Mat canvas;
        LetterboxGeometry geometry{0.0F, -1, -1, cv::Size()};
        std::vector<cv::Mat> bgr_channels;
        // Views of the request's own input tensor, one per RGB plane.
        cv::Mat input_planes[3];
        cv::Size image_size;
        Clock::time_point inference_start;
        double preprocess_ms = 0.0;
        bool busy = false;
    };

    static double elapsed_ms(Clock::time_point start, Clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    void setup_slot(Slot& slot) {
        slot.request = compiled_model_.create_infer_request();
        slot.canvas.create(input_size_, input_size_, CV_8UC3);
        slot.bgr_channels.resize(3);
        for (cv::Mat& channel : slot.bgr_channels) {
            channel = cv::Mat(input_size_, input_size_, CV_8UC1);
        }
        ov::Tensor input_tensor = slot.request.get_input_tensor();
        float* input_data = input_tensor.data<float>();
        const std::size_t plane_size =
            static_cast<std::size_t>(input_size_) *
            static_cast<std::size_t>(input_size_);
        for (int channel = 0; channel < 3; ++channel) {
            slot.input_planes[channel] = cv::Mat(
                input_size_,
                input_size_,
                CV_32FC1,
                input_data + static_cast<std::size_t>(channel) * plane_size);
        }
    }

    // Letterbox the image and write it as RGB CHW float in [0, 1] straight
    // into the slot's input tensor.
    void preprocess(Slot& slot, const cv::Mat& image) {
        if (image.empty()) {
            throw std::invalid_argument("The input image is empty.");
        }
        const LetterboxGeometry letterboxed =
            letterbox_geometry(image.size(), input_size_);
        if (!(letterboxed == slot.geometry)) {
            // Padding only changes when the input size changes.
            slot.canvas.setTo(cv::Scalar(114, 114, 114));
            slot.geometry = letterboxed;
        }
        cv::Mat resized_region = slot.canvas(cv::Rect(
            cv::Point(letterboxed.left_padding, letterboxed.top_padding),
            letterboxed.resized_size));
        cv::resize(
            image,
            resized_region,
            letterboxed.resized_size,
            0.0,
            0.0,
            cv::INTER_LINEAR);

        cv::split(slot.canvas, slot.bgr_channels);
        for (int channel = 0; channel < 3; ++channel) {
            slot.bgr_channels[2 - channel].convertTo(
                slot.input_planes[channel], CV_32F, 1.0 / 255.0);
        }
        slot.image_size = image.size();
    }

    std::vector<OpenVinoDetection> postprocess(Slot& slot) {
        const ov::Tensor output_tensor = slot.request.get_output_tensor();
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
                slot.geometry,
                slot.image_size);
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
        return detections;
    }

    // Postprocessing buffers, shared because postprocess() runs on the
    // calling thread only.
    std::vector<cv::Rect2d> boxes_;
    std::vector<float> confidences_;
    std::vector<int> retained_indices_;

    ov::Core core_;
    ov::CompiledModel compiled_model_;
    // Declared after compiled_model_ so the requests are destroyed first.
    std::vector<Slot> slots_;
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
    int max_detections,
    int infer_requests,
    const std::string& performance_hint)
    : implementation_{std::make_unique<Implementation>(
          model_path,
          device,
          input_size,
          confidence_threshold,
          nms_iou_threshold,
          max_detections,
          infer_requests,
          performance_hint)} {}

OpenVinoPersonDetector::~OpenVinoPersonDetector() = default;
OpenVinoPersonDetector::OpenVinoPersonDetector(
    OpenVinoPersonDetector&&) noexcept = default;
OpenVinoPersonDetector& OpenVinoPersonDetector::operator=(
    OpenVinoPersonDetector&&) noexcept = default;

OpenVinoDetectionResult OpenVinoPersonDetector::detect(const cv::Mat& image) {
    return implementation_->detect(image);
}

void OpenVinoPersonDetector::start(std::size_t slot, const cv::Mat& image) {
    implementation_->start(slot, image);
}

OpenVinoDetectionResult OpenVinoPersonDetector::finish(std::size_t slot) {
    return implementation_->finish(slot);
}

bool OpenVinoPersonDetector::ready(std::size_t slot) {
    return implementation_->ready(slot);
}

std::size_t OpenVinoPersonDetector::request_count() const {
    return implementation_->request_count();
}

std::string OpenVinoPersonDetector::performance_mode() const {
    return implementation_->performance_mode();
}
