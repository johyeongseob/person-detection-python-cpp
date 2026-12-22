// Video person detection benchmark with the OpenVINO detector.
//
// --source opencv     Stage A: OpenCV VideoCapture (FFmpeg backend).
// --source gstreamer  Stage B: GStreamer pipeline with a queue, read through
//                     appsink, so decoding runs ahead in its own threads.
// --requests N        Stage C (N > 1): asynchronous inference over N infer
//                     requests, so CPU work overlaps iGPU inference.
//                     --requests 0 uses OpenVINO's optimal number, and
//                     --hint sets the LATENCY or THROUGHPUT performance mode.
// All stages use the same detector code, so only one thing changes per stage.
//
// Each frame is split into decode, preprocess, inference and postprocess
// time. For GStreamer, "decode" is the time spent waiting for the next frame
// from appsink. "frame_total" is the frame latency, from reading a frame until
// its detections are ready. The video is processed --runs times; the summary is printed
// and saved as JSON under results/yolo11n/video/ unless --no-save is given.
#include "openvino_person_detector.hpp"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <openvino/openvino.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/version.hpp>
#include <opencv2/videoio.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kInputSize = 640;
constexpr float kConfidenceThreshold = 0.25F;
constexpr float kNmsIouThreshold = 0.70F;
constexpr int kMaxDetections = 100;
constexpr std::size_t kDefaultWarmupIterations = 10;
constexpr std::size_t kDefaultRuns = 3;
// Frames GStreamer may decode ahead of the detector (queue and appsink).
constexpr int kGstBufferedFrames = 4;

using Clock = std::chrono::steady_clock;

struct Options {
    std::filesystem::path video_path;
    std::filesystem::path model_path = "models/yolo11n/openvino/yolo11n.xml";
    std::filesystem::path output_path;
    std::string device = "GPU";
    std::string source = "opencv";
    // 1 runs detect() synchronously; more than 1 (or 0 for OpenVINO's
    // optimal number) pipelines frames over several async infer requests.
    int infer_requests = 1;
    std::string performance_hint;
    std::size_t warmup_iterations = kDefaultWarmupIterations;
    std::size_t runs = kDefaultRuns;
    bool save = true;
};

// Delivers decoded BGR frames one at a time.
class FrameSource {
public:
    virtual ~FrameSource() = default;
    // Returns false at the end of the video. The frame stays valid until the
    // next call.
    virtual bool read(cv::Mat& frame) = 0;
};

class OpenCvSource final : public FrameSource {
public:
    explicit OpenCvSource(const std::filesystem::path& path)
        // Pin the FFmpeg backend so the baseline does not silently switch to
        // OpenCV's GStreamer backend.
        : capture_(path.string(), cv::CAP_FFMPEG) {
        if (!capture_.isOpened()) {
            throw std::runtime_error("Failed to open video: " + path.string());
        }
    }

    bool read(cv::Mat& frame) override {
        return capture_.read(frame) && !frame.empty();
    }

private:
    cv::VideoCapture capture_;
};

std::string gstreamer_pipeline(const std::filesystem::path& path) {
    const std::string buffers = std::to_string(kGstBufferedFrames);
    return "filesrc location=\"" + path.string() +
           "\" ! qtdemux ! h264parse ! avdec_h264 ! queue max-size-buffers=" +
           buffers +
           " ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink "
           "sync=false drop=false max-buffers=" +
           buffers;
}

class GStreamerSource final : public FrameSource {
public:
    explicit GStreamerSource(const std::filesystem::path& path) {
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("Video not found: " + path.string());
        }
        GError* error = nullptr;
        pipeline_ = gst_parse_launch(gstreamer_pipeline(path).c_str(), &error);
        if (error != nullptr) {
            const std::string message = error->message;
            g_error_free(error);
            if (pipeline_ != nullptr) {
                gst_object_unref(pipeline_);
            }
            throw std::runtime_error("GStreamer pipeline error: " + message);
        }
        sink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) ==
            GST_STATE_CHANGE_FAILURE) {
            release();
            throw std::runtime_error("Failed to start the GStreamer pipeline.");
        }
    }

    ~GStreamerSource() override {
        release();
    }

    GStreamerSource(const GStreamerSource&) = delete;
    GStreamerSource& operator=(const GStreamerSource&) = delete;

    bool read(cv::Mat& frame) override {
        unmap_current();
        sample_ = gst_app_sink_pull_sample(GST_APP_SINK(sink_));
        if (sample_ == nullptr) {
            if (gst_app_sink_is_eos(GST_APP_SINK(sink_))) {
                return false;
            }
            throw std::runtime_error(
                "GStreamer stopped before the end: " + bus_error());
        }

        GstVideoInfo info;
        if (!gst_video_info_from_caps(&info, gst_sample_get_caps(sample_))) {
            throw std::runtime_error("Unexpected GStreamer caps.");
        }
        GstBuffer* buffer = gst_sample_get_buffer(sample_);
        if (!gst_buffer_map(buffer, &map_, GST_MAP_READ)) {
            throw std::runtime_error("Failed to map a GStreamer buffer.");
        }
        mapped_ = true;
        // Wrap the decoded buffer without copying. Rows may be padded, so
        // pass the stride; the buffer stays mapped until the next read.
        frame = cv::Mat(
            GST_VIDEO_INFO_HEIGHT(&info),
            GST_VIDEO_INFO_WIDTH(&info),
            CV_8UC3,
            map_.data,
            static_cast<std::size_t>(GST_VIDEO_INFO_PLANE_STRIDE(&info, 0)));
        return true;
    }

private:
    void unmap_current() {
        if (mapped_) {
            gst_buffer_unmap(gst_sample_get_buffer(sample_), &map_);
            mapped_ = false;
        }
        if (sample_ != nullptr) {
            gst_sample_unref(sample_);
            sample_ = nullptr;
        }
    }

    std::string bus_error() {
        GstBus* bus = gst_element_get_bus(pipeline_);
        GstMessage* message =
            gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
        std::string text = "unknown error";
        if (message != nullptr) {
            GError* error = nullptr;
            gst_message_parse_error(message, &error, nullptr);
            text = error->message;
            g_error_free(error);
            gst_message_unref(message);
        }
        gst_object_unref(bus);
        return text;
    }

    void release() {
        unmap_current();
        if (pipeline_ != nullptr) {
            gst_element_set_state(pipeline_, GST_STATE_NULL);
        }
        if (sink_ != nullptr) {
            gst_object_unref(sink_);
            sink_ = nullptr;
        }
        if (pipeline_ != nullptr) {
            gst_object_unref(pipeline_);
            pipeline_ = nullptr;
        }
    }

    GstElement* pipeline_ = nullptr;
    GstElement* sink_ = nullptr;
    GstSample* sample_ = nullptr;
    GstMapInfo map_{};
    bool mapped_ = false;
};

std::string gst_version_string_owned() {
    gchar* version = gst_version_string();
    std::string text = version;
    g_free(version);
    return text;
}

std::unique_ptr<FrameSource> open_source(
    const std::string& source,
    const std::filesystem::path& path) {
    if (source == "gstreamer") {
        return std::make_unique<GStreamerSource>(path);
    }
    return std::make_unique<OpenCvSource>(path);
}

bool is_async(const Options& options) {
    return options.infer_requests != 1 || !options.performance_hint.empty();
}

std::string pipeline_description(
    const Options& options,
    std::size_t request_count) {
    const bool gstreamer = options.source == "gstreamer";
    if (!is_async(options)) {
        return gstreamer ? "Stage B: GStreamer (avdec_h264 + queue + appsink) "
                           "+ sequential OpenVINO inference"
                         : "Stage A: OpenCV VideoCapture (FFmpeg) + "
                           "sequential OpenVINO inference";
    }
    return std::string(gstreamer ? "Stage C: GStreamer (avdec_h264 + queue + "
                                   "appsink)"
                                 : "OpenCV VideoCapture (FFmpeg)") +
           " + asynchronous OpenVINO inference with " +
           std::to_string(request_count) + " infer requests";
}

// Per-frame stage times in milliseconds, pooled over every run.
struct StageTimes {
    std::vector<double> decode;
    std::vector<double> preprocess;
    std::vector<double> inference;
    std::vector<double> postprocess;
    std::vector<double> frame;
};

struct RunSummary {
    std::size_t frames = 0;
    std::size_t detections = 0;
    double wall_seconds = 0.0;
    double cpu_seconds = 0.0;

    double fps() const {
        return static_cast<double>(frames) / wall_seconds;
    }
    // Average number of logical cores the process kept busy.
    double cpu_cores() const {
        return cpu_seconds / wall_seconds;
    }
};

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

Options parse_options(int argc, char* argv[]) {
    const std::string usage =
        "Usage: detect_person_video_openvino VIDEO [--model PATH] "
        "[--device CPU|GPU] [--source opencv|gstreamer] [--warmup N] "
        "[--requests N] [--hint LATENCY|THROUGHPUT] [--runs N] "
        "[--output PATH] [--no-save]";
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--model" && index + 1 < argc) {
            options.model_path = argv[++index];
        } else if (argument == "--device" && index + 1 < argc) {
            options.device = argv[++index];
        } else if (argument == "--source" && index + 1 < argc) {
            options.source = argv[++index];
            if (options.source != "opencv" && options.source != "gstreamer") {
                throw std::invalid_argument(usage);
            }
        } else if (argument == "--requests" && index + 1 < argc) {
            options.infer_requests = std::stoi(argv[++index]);
            if (options.infer_requests < 0) {
                throw std::invalid_argument(usage);
            }
        } else if (argument == "--hint" && index + 1 < argc) {
            options.performance_hint = argv[++index];
            if (options.performance_hint != "LATENCY" &&
                options.performance_hint != "THROUGHPUT") {
                throw std::invalid_argument(usage);
            }
        } else if (argument == "--warmup" && index + 1 < argc) {
            options.warmup_iterations = std::stoul(argv[++index]);
        } else if (argument == "--runs" && index + 1 < argc) {
            options.runs = std::stoul(argv[++index]);
        } else if (argument == "--output" && index + 1 < argc) {
            options.output_path = argv[++index];
        } else if (argument == "--no-save") {
            options.save = false;
        } else if (!argument.empty() && argument[0] != '-' &&
                   options.video_path.empty()) {
            options.video_path = argument;
        } else {
            throw std::invalid_argument(usage);
        }
    }
    if (options.video_path.empty() || options.runs == 0) {
        throw std::invalid_argument(usage);
    }
    if (options.output_path.empty()) {
        // e.g. MOT17-04_1080p_gstreamer_async4_openvino_gpu.json
        std::string pipeline = options.source;
        if (is_async(options)) {
            pipeline += "_async" + (options.infer_requests == 0
                                        ? std::string("auto")
                                        : std::to_string(options.infer_requests));
            if (!options.performance_hint.empty()) {
                pipeline += "_" + lowercase(options.performance_hint);
            }
        }
        options.output_path =
            std::filesystem::path("results/yolo11n/video") /
            (options.video_path.stem().string() + "_" + pipeline +
             "_openvino_" + lowercase(options.device) + ".json");
    }
    return options;
}

double process_cpu_seconds() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& value) {
        return static_cast<double>(value.tv_sec) +
               static_cast<double>(value.tv_usec) / 1e6;
    };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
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

// Keeps up to request_count() frames in flight: while the device runs
// inference for earlier frames, the CPU decodes, preprocesses and
// postprocesses others. Results are collected in frame order. The frame
// latency runs from reading a frame until its detections are ready.
void run_async(
    FrameSource& source,
    OpenVinoPersonDetector& detector,
    StageTimes& times,
    RunSummary& run) {
    struct InFlight {
        std::size_t slot;
        Clock::time_point decode_start;
        double decode_ms;
    };
    const std::size_t request_count = detector.request_count();
    std::deque<InFlight> in_flight;
    std::size_t next_slot = 0;
    cv::Mat frame;

    const auto collect_oldest = [&]() {
        const InFlight oldest = in_flight.front();
        in_flight.pop_front();
        const OpenVinoDetectionResult result = detector.finish(oldest.slot);
        const auto frame_end = Clock::now();
        times.decode.push_back(oldest.decode_ms);
        times.preprocess.push_back(result.preprocess_ms);
        times.inference.push_back(result.inference_ms);
        times.postprocess.push_back(result.postprocess_ms);
        times.frame.push_back(elapsed_ms(oldest.decode_start, frame_end));
        run.detections += result.detections.size();
        ++run.frames;
    };

    while (true) {
        const auto decode_start = Clock::now();
        if (!source.read(frame)) {
            break;
        }
        const double decode_ms = elapsed_ms(decode_start, Clock::now());
        // Slots are used in a ring, so when all are busy the next slot is
        // the oldest frame in flight.
        if (in_flight.size() == request_count) {
            collect_oldest();
        }
        detector.start(next_slot, frame);
        in_flight.push_back({next_slot, decode_start, decode_ms});
        next_slot = (next_slot + 1) % request_count;
    }
    while (!in_flight.empty()) {
        collect_oldest();
    }
}

RunSummary run_once(
    const Options& options,
    OpenVinoPersonDetector& detector,
    StageTimes& times) {
    const std::unique_ptr<FrameSource> source =
        open_source(options.source, options.video_path);
    RunSummary run;
    cv::Mat frame;

    const double cpu_start = process_cpu_seconds();
    const auto wall_start = Clock::now();
    if (is_async(options)) {
        run_async(*source, detector, times, run);
    } else {
        // Sequential: decode, then detect() on the same thread.
        while (true) {
            const auto decode_start = Clock::now();
            if (!source->read(frame)) {
                break;
            }
            const auto decode_end = Clock::now();
            const OpenVinoDetectionResult result = detector.detect(frame);
            const auto frame_end = Clock::now();

            times.decode.push_back(elapsed_ms(decode_start, decode_end));
            times.preprocess.push_back(result.preprocess_ms);
            times.inference.push_back(result.inference_ms);
            times.postprocess.push_back(result.postprocess_ms);
            times.frame.push_back(elapsed_ms(decode_start, frame_end));
            run.detections += result.detections.size();
            ++run.frames;
        }
    }
    run.wall_seconds =
        std::chrono::duration<double>(Clock::now() - wall_start).count();
    run.cpu_seconds = process_cpu_seconds() - cpu_start;

    if (run.frames == 0) {
        throw std::runtime_error("No frames were decoded.");
    }
    return run;
}

std::string json_string(const std::string& text) {
    std::string escaped = "\"";
    for (const char character : text) {
        if (character == '"' || character == '\\') {
            escaped += '\\';
        }
        escaped += character;
    }
    return escaped + "\"";
}

void write_stage(
    std::ostream& out,
    const std::string& name,
    const std::vector<double>& values,
    bool last) {
    out << "    " << json_string(name) << ": {\"mean_ms\": " << mean(values)
        << ", \"p50_ms\": " << percentile(values, 0.50)
        << ", \"p95_ms\": " << percentile(values, 0.95) << "}"
        << (last ? "\n" : ",\n");
}

template <typename Getter>
void write_run_values(
    std::ostream& out,
    const std::vector<RunSummary>& runs,
    Getter getter) {
    out << '[';
    for (std::size_t index = 0; index < runs.size(); ++index) {
        out << (index == 0 ? "" : ", ") << getter(runs[index]);
    }
    out << ']';
}

}  // namespace

int main(int argc, char* argv[]) {
    gst_init(&argc, &argv);
    try {
        const Options options = parse_options(argc, argv);

        OpenVinoPersonDetector detector{
            options.model_path.string(),
            options.device,
            kInputSize,
            kConfidenceThreshold,
            kNmsIouThreshold,
            kMaxDetections,
            options.infer_requests,
            options.performance_hint};
        const std::string device_name =
            ov::Core{}.get_property(options.device, ov::device::full_name);

        // Warm up the detector and the frame source (decoder and plugin
        // loading) on the first frame; every measured run reopens the video.
        {
            const std::unique_ptr<FrameSource> warmup_source =
                open_source(options.source, options.video_path);
            cv::Mat warmup_frame;
            if (!warmup_source->read(warmup_frame)) {
                throw std::runtime_error("Failed to read the first frame.");
            }
            for (std::size_t iteration = 0;
                 iteration < options.warmup_iterations;
                 ++iteration) {
                static_cast<void>(detector.detect(warmup_frame));
            }
            if (is_async(options)) {
                for (std::size_t slot = 0; slot < detector.request_count();
                     ++slot) {
                    detector.start(slot, warmup_frame);
                }
                for (std::size_t slot = 0; slot < detector.request_count();
                     ++slot) {
                    static_cast<void>(detector.finish(slot));
                }
            }
        }

        // Container metadata only; it does not depend on the frame source.
        cv::VideoCapture probe(options.video_path.string(), cv::CAP_FFMPEG);
        const int width = static_cast<int>(probe.get(cv::CAP_PROP_FRAME_WIDTH));
        const int height =
            static_cast<int>(probe.get(cv::CAP_PROP_FRAME_HEIGHT));
        const double source_fps = probe.get(cv::CAP_PROP_FPS);
        probe.release();
        const std::string description =
            pipeline_description(options, detector.request_count());
        const std::string performance_mode = detector.performance_mode();
        const std::string decoder =
            options.source == "gstreamer"
                ? gstreamer_pipeline(options.video_path)
                : "OpenCV FFMPEG";

        StageTimes times;
        std::vector<RunSummary> runs;
        std::cout << std::fixed << std::setprecision(2);
        for (std::size_t index = 0; index < options.runs; ++index) {
            runs.push_back(run_once(options, detector, times));
            const RunSummary& run = runs.back();
            std::cout << "Run " << index + 1 << '/' << options.runs << ": "
                      << run.fps() << " fps, " << run.frames << " frames, "
                      << run.detections << " detections, CPU "
                      << run.cpu_cores() << " cores\n";
        }

        std::vector<double> fps_values;
        std::vector<double> cpu_values;
        for (const RunSummary& run : runs) {
            fps_values.push_back(run.fps());
            cpu_values.push_back(run.cpu_cores());
        }
        const RunSummary& first = runs.front();
        const unsigned int logical_cores = std::thread::hardware_concurrency();

        std::cout << "\nVideo: " << options.video_path.string() << '\n'
                  << "Resolution: " << width << 'x' << height << " @ "
                  << source_fps << " fps\n"
                  << "Pipeline: " << description << '\n'
                  << "Infer requests: " << detector.request_count()
                  << " (performance mode " << performance_mode << ")\n"
                  << "Decoder: " << decoder << '\n'
                  << "Device: " << options.device << " (" << device_name
                  << ")\n"
                  << "Frames per run: " << first.frames << '\n'
                  << "Persons per frame: "
                  << static_cast<double>(first.detections) /
                         static_cast<double>(first.frames)
                  << '\n'
                  << "Throughput: " << mean(fps_values) << " fps (min "
                  << *std::min_element(fps_values.begin(), fps_values.end())
                  << ", max "
                  << *std::max_element(fps_values.begin(), fps_values.end())
                  << ")\n"
                  << "CPU: " << mean(cpu_values) << " of " << logical_cores
                  << " logical cores\n"
                  << "Stage times (mean / p50 / p95 ms)\n";
        const auto print_stage = [](const char* name,
                                    const std::vector<double>& values) {
            std::cout << "  " << std::left << std::setw(12) << name
                      << std::right << std::setw(7) << mean(values)
                      << std::setw(8) << percentile(values, 0.50)
                      << std::setw(8) << percentile(values, 0.95) << '\n';
        };
        print_stage("decode", times.decode);
        print_stage("preprocess", times.preprocess);
        print_stage("inference", times.inference);
        print_stage("postprocess", times.postprocess);
        print_stage("frame total", times.frame);

        if (!options.save) {
            return 0;
        }

        std::filesystem::create_directories(options.output_path.parent_path());
        std::ofstream file(options.output_path);
        if (!file) {
            throw std::runtime_error(
                "Failed to open " + options.output_path.string());
        }
        const ov::Version version = ov::get_openvino_version();
        file << std::setprecision(6) << std::fixed
             << "{\n"
             << "  \"pipeline\": {\n"
             << "    \"name\": " << json_string(options.source) << ",\n"
             << "    \"infer_requests\": " << detector.request_count()
             << ",\n"
             << "    \"asynchronous\": "
             << (is_async(options) ? "true" : "false") << ",\n"
             << "    \"performance_mode\": " << json_string(performance_mode)
             << ",\n"
             << "    \"description\": " << json_string(description)
             << ",\n"
             << "    \"decoder\": " << json_string(decoder)
             << "\n  },\n"
             << "  \"video\": {\n"
             << "    \"path\": " << json_string(options.video_path.string())
             << ",\n"
             << "    \"width\": " << width << ",\n"
             << "    \"height\": " << height << ",\n"
             << "    \"fps\": " << source_fps << ",\n"
             << "    \"frames\": " << first.frames << "\n  },\n"
             << "  \"model\": {\n"
             << "    \"path\": " << json_string(options.model_path.string())
             << ",\n"
             << "    \"input_size\": " << kInputSize << ",\n"
             << "    \"confidence_threshold\": " << kConfidenceThreshold
             << ",\n"
             << "    \"nms_iou_threshold\": " << kNmsIouThreshold << ",\n"
             << "    \"max_detections\": " << kMaxDetections << "\n  },\n"
             << "  \"device\": {\n"
             << "    \"openvino_device\": " << json_string(options.device)
             << ",\n"
             << "    \"name\": " << json_string(device_name) << ",\n"
             << "    \"logical_cpu_cores\": " << logical_cores << "\n  },\n"
             << "  \"runs\": {\n"
             << "    \"count\": " << runs.size() << ",\n"
             << "    \"warmup_iterations\": " << options.warmup_iterations
             << ",\n"
             << "    \"fps\": ";
        write_run_values(file, runs, [](const RunSummary& run) {
            return run.fps();
        });
        file << ",\n    \"wall_seconds\": ";
        write_run_values(file, runs, [](const RunSummary& run) {
            return run.wall_seconds;
        });
        file << ",\n    \"cpu_cores_used\": ";
        write_run_values(file, runs, [](const RunSummary& run) {
            return run.cpu_cores();
        });
        file << ",\n    \"detections\": ";
        write_run_values(file, runs, [](const RunSummary& run) {
            return run.detections;
        });
        file << "\n  },\n"
             << "  \"summary\": {\n"
             << "    \"mean_fps\": " << mean(fps_values) << ",\n"
             << "    \"mean_cpu_cores_used\": " << mean(cpu_values) << ",\n"
             << "    \"persons_per_frame\": "
             << static_cast<double>(first.detections) /
                    static_cast<double>(first.frames)
             << "\n  },\n"
             << "  \"stage_times\": {\n";
        write_stage(file, "decode", times.decode, false);
        write_stage(file, "preprocess", times.preprocess, false);
        write_stage(file, "inference", times.inference, false);
        write_stage(file, "postprocess", times.postprocess, false);
        write_stage(file, "frame_total", times.frame, true);
        file << "  },\n"
             << "  \"environment\": {\n"
             << "    \"openvino\": " << json_string(version.buildNumber)
             << ",\n"
             << "    \"opencv\": " << json_string(CV_VERSION) << ",\n"
             << "    \"gstreamer\": "
             << json_string(gst_version_string_owned()) << "\n  }\n"
             << "}\n";
        std::cout << "Saved: " << options.output_path.string() << '\n';
    } catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
