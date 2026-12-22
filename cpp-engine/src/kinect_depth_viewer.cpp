#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_tracking_pipeline.hpp"

#include <libfreenect.h>
#include <libfreenect_registration.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

struct ViewerOptions {
    int device_index{0};
    std::uint16_t min_depth_mm{500};
    std::uint16_t max_depth_mm{4500};
    bool robust_depth{false};
};

driver4vr::DepthTrackingConfig tracking_config(bool robust_depth) {
    driver4vr::DepthTrackingConfig config;
    config.detection.segmentation.robust_3d_sampling = robust_depth;
    return config;
}

class KinectDepthViewer {
public:
    explicit KinectDepthViewer(ViewerOptions options)
        : options_(options), tracking_pipeline_(tracking_config(options_.robust_depth)) {
        try {
            initialize();
        } catch (...) {
            close();
            throw;
        }
    }

    ~KinectDepthViewer() {
        close();
    }

    KinectDepthViewer(const KinectDepthViewer&) = delete;
    KinectDepthViewer& operator=(const KinectDepthViewer&) = delete;

    int run() {
        cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
        cv::resizeWindow(window_name_, 960, 720);

        std::cout << "Live Kinect depth viewer started.\n"
                  << "Controls: Q/Esc = quit, S = snapshot, R = start/stop recording, C = calibrate hand IDs.\n"
                  << "During calibration, press 1 if H1 is your anatomical LEFT hand, or 2 if H2 is LEFT.\n"
                  << "Depth range: " << options_.min_depth_mm << "-"
                  << options_.max_depth_mm << " mm\n";

        std::uint64_t displayed_frame = 0;
        bool running = true;
        while (running) {
            timeval timeout{};
            timeout.tv_sec = 0;
            timeout.tv_usec = 10000;

            const int event_result = freenect_process_events_timeout(context_, &timeout);
            if (event_result < 0) {
                throw std::runtime_error("Kinect event processing failed (device disconnected or USB error).");
            }

            if (has_frame_ && frame_index_ != displayed_frame) {
                render_frame();
                displayed_frame = frame_index_;
            }

            const int key = cv::waitKey(1) & 0xff;
            if (key == 27 || key == 'q' || key == 'Q') {
                running = false;
            } else if (key == 's' || key == 'S') {
                save_depth_frame(true);
            } else if (key == 'r' || key == 'R') {
                recording_active_ = !recording_active_;
                std::cout << (recording_active_ ? "Depth recording started.\n"
                                               : "Depth recording stopped.\n");
            } else if (key == 'c' || key == 'C') {
                hand_calibration_pending_ = true;
                std::cout << "Hand calibration: identify which numbered candidate is your anatomical LEFT hand.\n";
            } else if (hand_calibration_pending_ && (key == '1' || key == '2')) {
                calibrate_hand_ids(key == '1' ? 0U : 1U);
            }
        }

        cv::destroyWindow(window_name_);
        return 0;
    }

private:
    static constexpr const char* window_name_ = "Driver4VR - Kinect 360 Depth";

    static void depth_callback(freenect_device* device, void* depth, std::uint32_t timestamp) {
        auto* self = static_cast<KinectDepthViewer*>(freenect_get_user(device));
        if (self == nullptr || depth == nullptr || self->mode_.width <= 0 || self->mode_.height <= 0) {
            return;
        }

        const auto width = static_cast<std::size_t>(self->mode_.width);
        const auto height = static_cast<std::size_t>(self->mode_.height);
        const auto pixel_count = width * height;
        const auto* first = static_cast<const std::uint16_t*>(depth);

        self->latest_frame_.width = width;
        self->latest_frame_.height = height;
        if (self->latest_frame_.depth_mm.size() != pixel_count) {
            self->latest_frame_.depth_mm.resize(pixel_count);
        }
        std::copy(first, first + pixel_count, self->latest_frame_.depth_mm.begin());

        const auto received_at = Clock::now();
        ++self->capture_frame_count_;
        const double fps_elapsed = std::chrono::duration<double>(
            received_at - self->capture_fps_window_start_).count();
        if (fps_elapsed >= 1.0) {
            self->capture_fps_ = static_cast<double>(self->capture_frame_count_) / fps_elapsed;
            self->capture_frame_count_ = 0;
            self->capture_fps_window_start_ = received_at;
        }

        self->sensor_timestamp_ticks_ = timestamp;
        self->received_at_ = received_at;
        ++self->frame_index_;
        self->has_frame_ = true;
    }

    driver4vr::CameraIntrinsics query_device_intrinsics() const {
        constexpr int reference_depth_mm = 1000;
        constexpr int sample_offset_px = 100;
        double right_x_mm = 0.0;
        double right_y_mm = 0.0;
        double lower_x_mm = 0.0;
        double lower_y_mm = 0.0;

        // libfreenect uses the Kinect's factory registration/zero-plane calibration.
        freenect_camera_to_world(device_, 320 + sample_offset_px, 240,
                                 reference_depth_mm, &right_x_mm, &right_y_mm);
        freenect_camera_to_world(device_, 320, 240 + sample_offset_px,
                                 reference_depth_mm, &lower_x_mm, &lower_y_mm);

        if (!std::isfinite(right_x_mm) || !std::isfinite(lower_y_mm) ||
            right_x_mm <= 0.0 || lower_y_mm <= 0.0) {
            throw std::runtime_error("Kinect factory calibration returned invalid camera coordinates.");
        }

        const double fx = static_cast<double>(sample_offset_px * reference_depth_mm) / right_x_mm;
        const double fy = static_cast<double>(sample_offset_px * reference_depth_mm) / lower_y_mm;
        driver4vr::CameraIntrinsics result{
            static_cast<float>(fx), static_cast<float>(fy), 320.0F, 240.0F
        };
        if (!driver4vr::valid_camera_intrinsics(result)) {
            throw std::runtime_error("Could not derive valid depth-camera intrinsics from libfreenect.");
        }
        return result;
    }

    void initialize() {
        if (options_.max_depth_mm <= options_.min_depth_mm) {
            throw std::invalid_argument("Maximum depth must be greater than minimum depth.");
        }

        if (freenect_init(&context_, nullptr) < 0 || context_ == nullptr) {
            throw std::runtime_error("libfreenect could not initialize USB access.");
        }

        freenect_set_log_level(context_, FREENECT_LOG_ERROR);
        // Only claim the camera interface; the motor and audio interfaces are not needed.
        freenect_select_subdevices(context_, FREENECT_DEVICE_CAMERA);

        const int device_count = freenect_num_devices(context_);
        if (device_count < 0) {
            throw std::runtime_error("Could not enumerate Kinect devices.");
        }
        if (device_count == 0) {
            throw std::runtime_error("No Kinect v1 camera detected. Check USB, power, and udev permissions.");
        }
        if (options_.device_index < 0 || options_.device_index >= device_count) {
            throw std::invalid_argument("Requested Kinect device index is out of range.");
        }

        std::cout << "Kinect cameras detected: " << device_count << '\n';
        if (freenect_open_device(context_, &device_, options_.device_index) < 0 || device_ == nullptr) {
            throw std::runtime_error("Could not open Kinect camera. Check permissions and close other Kinect applications.");
        }

        mode_ = freenect_find_depth_mode(FREENECT_RESOLUTION_MEDIUM, FREENECT_DEPTH_MM);
        if (!mode_.is_valid || mode_.width <= 0 || mode_.height <= 0 ||
            mode_.bytes != static_cast<int>(mode_.width) * static_cast<int>(mode_.height) * 2) {
            throw std::runtime_error("libfreenect does not expose the expected 640x480 millimetre depth mode.");
        }

        if (freenect_set_depth_mode(device_, mode_) < 0) {
            throw std::runtime_error("Could not set Kinect depth mode to millimetres.");
        }

        freenect_set_user(device_, this);
        freenect_set_depth_callback(device_, &KinectDepthViewer::depth_callback);
        if (freenect_start_depth(device_) < 0) {
            throw std::runtime_error("Could not start the Kinect depth stream.");
        }
        streaming_ = true;

        intrinsics_ = query_device_intrinsics();
        const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        session_directory_ = std::filesystem::path("recordings") /
            ("kinect-" + std::to_string(epoch_ms));
        std::filesystem::create_directories(session_directory_);
        driver4vr::save_camera_intrinsics(session_directory_ / "camera_intrinsics.txt", intrinsics_);
        recording_metadata_.open(session_directory_ / "recording.csv", std::ios::trunc);
        if (!recording_metadata_) {
            throw std::runtime_error("Could not create recording metadata file.");
        }
        recording_metadata_ << "filename,frame_index,sensor_timestamp_ticks,arrival_monotonic_ns\n";
        std::cout << "Kinect intrinsics saved: fx=" << intrinsics_.fx
                  << ", fy=" << intrinsics_.fy << ", cx=" << intrinsics_.cx
                  << ", cy=" << intrinsics_.cy << '\n';
    }

    void calibrate_hand_ids(std::size_t left_candidate_index) {
        if (tracking_output_.hand_candidates.size() != 2) {
            std::cout << "Calibration needs exactly two visible hand candidates; "
                         "move both hands apart and try again.\n";
            return;
        }
        if (left_candidate_index >= tracking_output_.hand_candidates.size()) {
            return;
        }

        const std::size_t right_candidate_index = 1U - left_candidate_index;
        const auto& left = tracking_output_.hand_candidates[left_candidate_index];
        const auto& right = tracking_output_.hand_candidates[right_candidate_index];
        try {
            tracking_pipeline_.calibrate_hands(
                left.position_m, right.position_m, latest_tracking_timestamp_ns_,
                std::min(left.confidence, right.confidence));
            hand_calibrated_ = true;
            hand_calibration_pending_ = false;
            std::cout << "Hand IDs calibrated: H" << (left_candidate_index + 1U)
                      << " = anatomical LEFT, H" << (right_candidate_index + 1U)
                      << " = anatomical RIGHT.\n";
        } catch (const std::exception& error) {
            std::cout << "Hand calibration not accepted: " << error.what() << '\n';
        }
    }

    bool project_to_pixel(const driver4vr::Point3f& point, cv::Point& pixel) const {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z) || point.z <= 0.05F) {
            return false;
        }
        const float u = intrinsics_.fx * point.x / point.z + intrinsics_.cx;
        const float v = intrinsics_.fy * point.y / point.z + intrinsics_.cy;
        if (!std::isfinite(u) || !std::isfinite(v) ||
            u < 0.0F || v < 0.0F ||
            u >= static_cast<float>(latest_frame_.width) ||
            v >= static_cast<float>(latest_frame_.height)) {
            return false;
        }
        pixel = cv::Point(static_cast<int>(std::lround(u)),
                          static_cast<int>(std::lround(v)));
        return true;
    }

    void draw_tracking_overlay(cv::Mat& image) const {
        if (tracking_output_.head.position.state != driver4vr::TrackingState::Lost) {
            cv::Point head_pixel;
            if (project_to_pixel(tracking_output_.head.position.position_m, head_pixel)) {
                cv::circle(image, head_pixel, 10, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
                cv::putText(image, "HEAD", head_pixel + cv::Point(12, -8),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5,
                            cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            }
        }

        if (hand_calibrated_ && !tracking_output_.hand_identity_ambiguous &&
            !hand_calibration_pending_) {
            const auto draw_hand = [this, &image](
                const driver4vr::TrackedPoint& hand, const char* label,
                const cv::Scalar& color) {
                if (hand.state == driver4vr::TrackingState::Lost) {
                    return;
                }
                cv::Point point;
                if (project_to_pixel(hand.position_m, point)) {
                    cv::circle(image, point, 8, color, 2, cv::LINE_AA);
                    const std::string text = std::string(label) +
                        (hand.state == driver4vr::TrackingState::Predicted ? " ?" : "");
                    cv::putText(image, text, point + cv::Point(10, -8),
                                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
                }
            };
            draw_hand(tracking_output_.left_hand, "LEFT", cv::Scalar(255, 140, 0));
            draw_hand(tracking_output_.right_hand, "RIGHT", cv::Scalar(0, 220, 255));
        } else {
            for (std::size_t i = 0; i < tracking_output_.hand_candidates.size(); ++i) {
                const auto& candidate = tracking_output_.hand_candidates[i];
                const cv::Point point(
                    static_cast<int>(std::lround(candidate.center_x_px)),
                    static_cast<int>(std::lround(candidate.center_y_px)));
                cv::circle(image, point, 8, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
                const std::string label = "H" + std::to_string(i + 1U);
                cv::putText(image, label, point + cv::Point(10, -8),
                            cv::FONT_HERSHEY_SIMPLEX, 0.55,
                            cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
            }
        }

        const char* hand_status = hand_calibrated_
            ? (tracking_output_.hand_identity_ambiguous ? "Hand IDs: AMBIGUOUS" : "Hand IDs: calibrated")
            : "Hand IDs: not calibrated (press C)";
        cv::putText(image, hand_status, cv::Point(12, 74),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48,
                    hand_calibrated_ && !tracking_output_.hand_identity_ambiguous
                        ? cv::Scalar(100, 255, 100) : cv::Scalar(255, 255, 255),
                    1, cv::LINE_AA);
        if (recording_active_) {
            cv::putText(image, "RECORDING", cv::Point(12, 124),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }

        if (hand_calibration_pending_) {
            cv::putText(image, "CALIBRATION: press 1 if H1 is LEFT, or 2 if H2 is LEFT",
                        cv::Point(12, 99), cv::FONT_HERSHEY_SIMPLEX, 0.43,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }

    void close() noexcept {
        recording_active_ = false;
        if (recording_metadata_.is_open()) {
            recording_metadata_.flush();
            recording_metadata_.close();
        }
        if (device_ != nullptr) {
            if (streaming_) {
                freenect_stop_depth(device_);
                streaming_ = false;
            }
            freenect_close_device(device_);
            device_ = nullptr;
        }
        if (context_ != nullptr) {
            freenect_shutdown(context_);
            context_ = nullptr;
        }
    }

    void render_frame() {
        const auto render_start = Clock::now();
        latest_tracking_timestamp_ns_ = static_cast<driver4vr::TimestampNs>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                received_at_.time_since_epoch()).count());
        tracking_output_ = tracking_pipeline_.process(
            latest_frame_, intrinsics_, latest_tracking_timestamp_ns_);

        cv::Mat depth(static_cast<int>(latest_frame_.height),
                      static_cast<int>(latest_frame_.width),
                      CV_16UC1,
                      latest_frame_.depth_mm.data());

        cv::Mat valid_mask;
        cv::inRange(depth,
                    cv::Scalar(options_.min_depth_mm),
                    cv::Scalar(options_.max_depth_mm),
                    valid_mask);

        cv::Mat grayscale;
        const double scale = 255.0 /
            static_cast<double>(options_.max_depth_mm - options_.min_depth_mm);
        grayscale.create(depth.rows, depth.cols, CV_8UC1);
        depth.convertTo(grayscale, CV_8UC1, scale,
                        -static_cast<double>(options_.min_depth_mm) * scale);

        cv::Mat color;
        cv::applyColorMap(grayscale, color, cv::COLORMAP_TURBO);
        color.setTo(cv::Scalar(0, 0, 0), valid_mask == 0);

        const auto now = Clock::now();
        const double age_ms = std::chrono::duration<double, std::milli>(now - received_at_).count();
        const double render_ms = std::chrono::duration<double, std::milli>(now - render_start).count();

        std::ostringstream line1;
        line1 << std::fixed << std::setprecision(1) << "Capture FPS: " << capture_fps_
              << "   Render: " << std::setprecision(2) << render_ms << " ms"
              << "   Frame age: " << age_ms << " ms";
        cv::putText(color, line1.str(), cv::Point(12, 24),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        std::ostringstream line2;
        line2 << "Depth: " << options_.min_depth_mm << "-" << options_.max_depth_mm
              << " mm   Frame: " << frame_index_
              << "   Kinect clock: " << sensor_timestamp_ticks_ << " ticks";
        cv::putText(color, line2.str(), cv::Point(12, 49),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        draw_tracking_overlay(color);
        cv::putText(color, "Q/Esc: quit   S: snapshot   R: recording   C: calibrate hands",
                    cv::Point(12, color.rows - 14), cv::FONT_HERSHEY_SIMPLEX,
                    0.45, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        if (recording_active_) {
            save_depth_frame(false);
        }
        cv::imshow(window_name_, color);
    }

    void save_depth_frame(bool announce) {
        if (!has_frame_ || !latest_frame_.valid()) {
            if (announce) {
                std::cout << "No depth frame received yet; nothing to save.\n";
            }
            return;
        }

        ++saved_frame_count_;
        std::ostringstream filename;
        filename << "depth_" << std::setw(6) << std::setfill('0')
                 << saved_frame_count_ << ".pgm";
        const auto path = session_directory_ / filename.str();

        std::ofstream output(path, std::ios::binary);
        if (!output) {
            throw std::runtime_error("Could not create depth frame: " + path.string());
        }

        output << "P5\n" << latest_frame_.width << ' ' << latest_frame_.height
               << "\n" << FREENECT_DEPTH_MM_MAX_VALUE << "\n";
        for (const std::uint16_t value : latest_frame_.depth_mm) {
            const char high = static_cast<char>((value >> 8U) & 0xffU);
            const char low = static_cast<char>(value & 0xffU);
            output.put(high);
            output.put(low);
        }
        output.close();
        if (!output) {
            throw std::runtime_error("Failed while writing depth frame: " + path.string());
        }

        if (recording_metadata_) {
            recording_metadata_ << filename.str() << ',' << frame_index_ << ','
                                << sensor_timestamp_ticks_ << ','
                                << latest_tracking_timestamp_ns_ << '\n';
            if (!recording_metadata_) {
                throw std::runtime_error("Failed while writing recording metadata.");
            }
            if (saved_frame_count_ % 30U == 0U) {
                recording_metadata_.flush();
            }
        }

        if (announce) {
            std::cout << "Saved " << path.string() << '\n';
        }
    }

    ViewerOptions options_;
    driver4vr::CameraIntrinsics intrinsics_{};
    driver4vr::DepthTrackingPipeline tracking_pipeline_{};
    driver4vr::DepthTrackingFrame tracking_output_{};
    driver4vr::TimestampNs latest_tracking_timestamp_ns_{0};
    bool hand_calibrated_{false};
    bool hand_calibration_pending_{false};
    bool recording_active_{false};
    std::ofstream recording_metadata_;
    freenect_context* context_{nullptr};
    freenect_device* device_{nullptr};
    freenect_frame_mode mode_{};
    bool streaming_{false};
    bool has_frame_{false};

    driver4vr::DepthFrame latest_frame_;
    Clock::time_point received_at_{};
    Clock::time_point capture_fps_window_start_{Clock::now()};
    std::uint32_t sensor_timestamp_ticks_{0};
    std::uint64_t frame_index_{0};
    std::uint64_t saved_frame_count_{0};
    std::uint64_t capture_frame_count_{0};
    double capture_fps_{0.0};
    std::filesystem::path session_directory_;
};

std::uint16_t parse_depth_value(const std::string& value, const char* option_name) {
    std::size_t used = 0;
    unsigned long parsed = 0;
    try {
        parsed = std::stoul(value, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid value for ") + option_name + ".");
    }
    if (used != value.size() || parsed == 0 || parsed > FREENECT_DEPTH_MM_MAX_VALUE) {
        throw std::invalid_argument(std::string(option_name) + " must be between 1 and 10000.");
    }
    return static_cast<std::uint16_t>(parsed);
}

ViewerOptions parse_options(int argc, char** argv) {
    ViewerOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: driver4vr_kinect_viewer [--device-index N] [--min-mm N] [--max-mm N] [--robust-depth]\n";
            std::exit(0);
        }
        if (argument == "--robust-depth") {
            options.robust_depth = true;
            continue;
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value after " + argument + ".");
        }
        const std::string value(argv[++i]);
        if (argument == "--device-index") {
            std::size_t used = 0;
            const int parsed = std::stoi(value, &used);
            if (used != value.size() || parsed < 0) {
                throw std::invalid_argument("--device-index must be a non-negative integer.");
            }
            options.device_index = parsed;
        } else if (argument == "--min-mm") {
            options.min_depth_mm = parse_depth_value(value, "--min-mm");
        } else if (argument == "--max-mm") {
            options.max_depth_mm = parse_depth_value(value, "--max-mm");
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }
    if (options.max_depth_mm <= options.min_depth_mm) {
        throw std::invalid_argument("--max-mm must be greater than --min-mm.");
    }
    return options;
}

} // namespace

int main(int argc, char** argv) {
    try {
        KinectDepthViewer viewer(parse_options(argc, argv));
        return viewer.run();
    } catch (const std::exception& error) {
        std::cerr << "Kinect viewer error: " << error.what() << '\n';
        return 1;
    }
}
