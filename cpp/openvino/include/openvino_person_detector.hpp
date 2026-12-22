#pragma once

#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

struct OpenVinoDetection {
    int class_id;
    float confidence;
    cv::Rect2d box;
};

struct OpenVinoDetectionResult {
    std::vector<OpenVinoDetection> detections;
    // detect(): OpenVINO infer() only, as reported in the Phase 1 image
    // benchmark. finish(): from start_async() until the result is collected,
    // which includes time queued behind other in-flight requests.
    double inference_ms;
    // Letterbox, BGR->RGB, normalization and copy into the input tensor.
    double preprocess_ms;
    // Candidate filtering, box restoration and NMS.
    double postprocess_ms;
};

class OpenVinoPersonDetector {
public:
    // infer_requests: number of OpenVINO infer requests for start()/finish();
    // 0 uses the compiled model's optimal number. performance_hint: empty for
    // the device default, or "LATENCY" / "THROUGHPUT".
    OpenVinoPersonDetector(
        const std::string& model_path,
        const std::string& device,
        int input_size,
        float confidence_threshold,
        float nms_iou_threshold,
        int max_detections,
        int infer_requests = 1,
        const std::string& performance_hint = "");

    ~OpenVinoPersonDetector();

    OpenVinoPersonDetector(const OpenVinoPersonDetector&) = delete;
    OpenVinoPersonDetector& operator=(const OpenVinoPersonDetector&) = delete;
    OpenVinoPersonDetector(OpenVinoPersonDetector&&) noexcept;
    OpenVinoPersonDetector& operator=(OpenVinoPersonDetector&&) noexcept;

    // Synchronous detection on infer request 0.
    OpenVinoDetectionResult detect(const cv::Mat& image);

    // Asynchronous detection. start() preprocesses the image into infer
    // request `slot` and returns without waiting; the image may change
    // afterwards. finish() waits for that request and postprocesses it.
    void start(std::size_t slot, const cv::Mat& image);
    OpenVinoDetectionResult finish(std::size_t slot);
    // True when the request in `slot` has finished, so finish() will not
    // wait. Does not block.
    bool ready(std::size_t slot);

    std::size_t request_count() const;
    // Performance mode the model was compiled with, e.g. "LATENCY".
    std::string performance_mode() const;

private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};
