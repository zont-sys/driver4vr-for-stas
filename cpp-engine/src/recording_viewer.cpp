#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/depth_tracking_pipeline.hpp"
#include "driver4vr/pgm_sequence.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::filesystem::path recording_directory;
    std::uint16_t min_depth_mm{500};
    std::uint16_t max_depth_mm{4500};
    double fps{30.0};
};

class RecordingViewer {
public:
    explicit RecordingViewer(Options options)
        : options_(std::move(options)), sequence_(options_.recording_directory) {
        if (options_.max_depth_mm <= options_.min_depth_mm) {
            throw std::invalid_argument("--max-mm must be greater than --min-mm");
        }
        if (!std::isfinite(options_.fps) || options_.fps < 1.0 || options_.fps > 120.0) {
            throw std::invalid_argument("--fps must be between 1 and 120");
        }

        const auto calibration = sequence_.directory() / "camera_intrinsics.txt";
        if (!std::filesystem::exists(calibration)) {
            throw std::runtime_error(
                "Recording has no camera_intrinsics.txt. Accurate 3D replay requires saved Kinect calibration.");
        }
        intrinsics_ = driver4vr::load_camera_intrinsics(calibration);
        if (!advance_frame()) {
            throw std::runtime_error("Recording contains no readable depth frames.");
        }
    }

    int run() {
        cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
        cv::resizeWindow(window_name_, 960, 720);

        std::cout << "Offline Kinect recording viewer\n"
                  << "Recording: " << sequence_.directory().string() << '\n'
                  << "Frames: " << sequence_.frame_count() << '\n'
                  << "Controls: SPACE play/pause, N next, R restart, +/- speed, O overlay, Q/Esc quit.\n";

        auto next_frame_at = Clock::now() +
            std::chrono::duration_cast<Clock::duration>(frame_interval());
        bool running = true;
        bool dirty = true;

        while (running) {
            const auto now = Clock::now();
            if (playing_ && now >= next_frame_at) {
                if (advance_frame()) {
                    dirty = true;
                } else {
                    playing_ = false;
                    dirty = true;
                    std::cout << "Reached end of recording.\n";
                }
                next_frame_at = Clock::now() +
                    std::chrono::duration_cast<Clock::duration>(frame_interval());
            }

            if (dirty) {
                render_frame();
                dirty = false;
            }

            const int key = cv::waitKey(playing_ ? 1 : 15) & 0xff;
            if (key == 27 || key == 'q' || key == 'Q') {
                running = false;
            } else if (key == ' ') {
                playing_ = !playing_;
                next_frame_at = Clock::now() +
                    std::chrono::duration_cast<Clock::duration>(frame_interval());
                dirty = true;
            } else if (key == 'n' || key == 'N') {
                playing_ = false;
                dirty = advance_frame();
            } else if (key == 'r' || key == 'R') {
                restart();
                dirty = true;
            } else if (key == '+' || key == '=') {
                speed_ = std::min(4.0, speed_ * 1.25);
                dirty = true;
            } else if (key == '-' || key == '_') {
                speed_ = std::max(0.10, speed_ / 1.25);
                dirty = true;
            } else if (key == 'o' || key == 'O') {
                show_overlay_ = !show_overlay_;
                dirty = true;
            }
        }

        cv::destroyWindow(window_name_);
        return 0;
    }

private:
    static constexpr const char* window_name_ = "Driver4VR - Kinect Recording (offline)";

    std::chrono::duration<double> frame_interval() const {
        return std::chrono::duration<double>(1.0 / (options_.fps * speed_));
    }

    bool advance_frame() {
        auto frame = sequence_.next();
        if (!frame) {
            return false;
        }

        latest_frame_ = std::move(*frame);
        latest_metadata_ = sequence_.current_metadata();

        driver4vr::TimestampNs timestamp = 0;
        if (latest_metadata_ && latest_metadata_->arrival_monotonic_ns > last_timestamp_ns_) {
            timestamp = latest_metadata_->arrival_monotonic_ns;
        }
        if (timestamp <= last_timestamp_ns_) {
            timestamp = last_timestamp_ns_ + 33'333'333ULL;
        }
        last_timestamp_ns_ = timestamp;

        tracking_output_ = tracking_pipeline_.process(
            latest_frame_, intrinsics_, latest_timestamp_ns_ = timestamp);
        return true;
    }

    void restart() {
        sequence_.rewind();
        tracking_pipeline_.reset();
        last_timestamp_ns_ = 0;
        latest_timestamp_ns_ = 0;
        latest_metadata_.reset();
        playing_ = true;
        if (!advance_frame()) {
            throw std::runtime_error("Could not restart recording.");
        }
    }

    void draw_tracking_overlay(cv::Mat& image) const {
        if (!show_overlay_) {
            return;
        }

        if (tracking_output_.body_found && tracking_output_.body_bounds_valid) {
            const cv::Point top_left(
                static_cast<int>(tracking_output_.body_min_x_px),
                static_cast<int>(tracking_output_.body_min_y_px));
            const cv::Point bottom_right(
                static_cast<int>(tracking_output_.body_max_x_px),
                static_cast<int>(tracking_output_.body_max_y_px));
            cv::rectangle(image, top_left, bottom_right, cv::Scalar(40, 255, 40), 2, cv::LINE_AA);
            cv::putText(image, "PERSON", top_left + cv::Point(0, -8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55,
                        cv::Scalar(40, 255, 40), 2, cv::LINE_AA);
        }

        if (tracking_output_.head.position.state != driver4vr::TrackingState::Lost) {
            const auto& p = tracking_output_.head.position.position_m;
            if (p.z > 0.05F) {
                const float u = intrinsics_.fx * p.x / p.z + intrinsics_.cx;
                const float v = intrinsics_.fy * p.y / p.z + intrinsics_.cy;
                if (std::isfinite(u) && std::isfinite(v) &&
                    u >= 0.0F && v >= 0.0F &&
                    u < static_cast<float>(image.cols) &&
                    v < static_cast<float>(image.rows)) {
                    const cv::Point center(static_cast<int>(std::lround(u)),
                                           static_cast<int>(std::lround(v)));
                    cv::circle(image, center, 10, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
                    cv::putText(image, "HEAD", center + cv::Point(12, -8),
                                cv::FONT_HERSHEY_SIMPLEX, 0.48,
                                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
                }
            }
        }

        for (std::size_t i = 0; i < tracking_output_.hand_candidates.size(); ++i) {
            const auto& hand = tracking_output_.hand_candidates[i];
            const cv::Point center(
                static_cast<int>(std::lround(hand.center_x_px)),
                static_cast<int>(std::lround(hand.center_y_px)));
            cv::circle(image, center, 8, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
            cv::putText(image, "H" + std::to_string(i + 1U),
                        center + cv::Point(10, -8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }

    void render_frame() {
        if (!latest_frame_.valid()) {
            return;
        }

        cv::Mat depth(static_cast<int>(latest_frame_.height),
                      static_cast<int>(latest_frame_.width),
                      CV_16UC1,
                      latest_frame_.depth_mm.data());

        cv::Mat valid_mask;
        cv::inRange(depth, cv::Scalar(options_.min_depth_mm),
                    cv::Scalar(options_.max_depth_mm), valid_mask);

        cv::Mat grayscale;
        const double scale = 255.0 /
            static_cast<double>(options_.max_depth_mm - options_.min_depth_mm);
        depth.convertTo(grayscale, CV_8UC1, scale,
                        -static_cast<double>(options_.min_depth_mm) * scale);

        cv::Mat color;
        cv::applyColorMap(grayscale, color, cv::COLORMAP_TURBO);
        color.setTo(cv::Scalar(0, 0, 0), valid_mask == 0);

        draw_tracking_overlay(color);

        const char* body_status = tracking_output_.body_found ? "FOUND" : "NOT FOUND";
        const cv::Scalar body_color = tracking_output_.body_found
            ? cv::Scalar(40, 255, 40) : cv::Scalar(40, 40, 255);
        std::ostringstream line1;
        line1 << "Frame " << sequence_.frames_read() << '/' << sequence_.frame_count()
              << "   " << (playing_ ? "PLAY" : "PAUSE")
              << "   Speed " << std::fixed << std::setprecision(2) << speed_ << "x"
              << "   Person: " << body_status;
        cv::putText(color, line1.str(), cv::Point(10, 22),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, body_color, 1, cv::LINE_AA);

        std::ostringstream line2;
        line2 << "Head: "
              << (tracking_output_.head.position.state == driver4vr::TrackingState::Lost
                      ? "LOST" : "FOUND")
              << "   Hand proposals: " << tracking_output_.hand_candidates.size()
              << "   Head profile: "
              << (tracking_output_.head_profile_used ? "3D" : "fallback");
        cv::putText(color, line2.str(), cv::Point(10, 44),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        std::ostringstream line3;
        line3 << "Body size (mm): ";
        if (tracking_output_.body_found && tracking_output_.body_size_valid) {
            line3 << std::fixed << std::setprecision(0)
                  << tracking_output_.body_width_mm << " x "
                  << tracking_output_.body_height_mm << " x "
                  << tracking_output_.body_depth_mm;
        } else {
            line3 << "n/a";
        }
        cv::putText(color, line3.str(), cv::Point(10, 66),
                    cv::FONT_HERSHEY_SIMPLEX, 0.43,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        std::ostringstream line4;
        line4 << "Depth " << options_.min_depth_mm << "-" << options_.max_depth_mm << " mm";
        if (latest_metadata_) {
            line4 << "   Sensor " << latest_metadata_->sensor_timestamp_ms << " ms"
                  << "   Source frame " << latest_metadata_->frame_index;
        }
        cv::putText(color, line4.str(), cv::Point(10, 88),
                    cv::FONT_HERSHEY_SIMPLEX, 0.40,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        cv::putText(color,
                    "SPACE play/pause | N next | R restart | +/- speed | O overlay | Q quit",
                    cv::Point(10, color.rows - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.39,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        cv::imshow(window_name_, color);
    }

    Options options_;
    driver4vr::PgmSequenceSource sequence_;
    driver4vr::CameraIntrinsics intrinsics_{};
    driver4vr::DepthTrackingPipeline tracking_pipeline_{};
    driver4vr::DepthTrackingFrame tracking_output_{};
    driver4vr::DepthFrame latest_frame_;
    std::optional<driver4vr::RecordedDepthFrameMetadata> latest_metadata_;
    driver4vr::TimestampNs last_timestamp_ns_{0};
    driver4vr::TimestampNs latest_timestamp_ns_{0};
    bool playing_{true};
    bool show_overlay_{true};
    double speed_{1.0};
};

std::uint16_t parse_depth_value(const std::string& value, const char* option_name) {
    std::size_t used = 0;
    unsigned long parsed = 0;
    try {
        parsed = std::stoul(value, &used);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("Invalid value for ") + option_name);
    }
    if (used != value.size() || parsed == 0 || parsed > 10000) {
        throw std::invalid_argument(std::string(option_name) + " must be between 1 and 10000");
    }
    return static_cast<std::uint16_t>(parsed);
}

Options parse_options(int argc, char** argv) {
    if (argc < 2) {
        throw std::invalid_argument(
            "Usage: driver4vr_recording_viewer <recording-directory> [--min-mm N] [--max-mm N] [--fps N]");
    }

    Options options;
    options.recording_directory = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value after " + argument);
        }
        const std::string value(argv[++i]);
        if (argument == "--min-mm") {
            options.min_depth_mm = parse_depth_value(value, "--min-mm");
        } else if (argument == "--max-mm") {
            options.max_depth_mm = parse_depth_value(value, "--max-mm");
        } else if (argument == "--fps") {
            std::size_t used = 0;
            try {
                options.fps = std::stod(value, &used);
            } catch (const std::exception&) {
                throw std::invalid_argument("--fps must be a number");
            }
            if (used != value.size() || !std::isfinite(options.fps) ||
                options.fps < 1.0 || options.fps > 120.0) {
                throw std::invalid_argument("--fps must be between 1 and 120");
            }
        } else {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }
    return options;
}

} // namespace

int main(int argc, char** argv) {
    try {
        RecordingViewer viewer(parse_options(argc, argv));
        return viewer.run();
    } catch (const std::exception& error) {
        std::cerr << "Recording viewer error: " << error.what() << '\n';
        return 1;
    }
}
