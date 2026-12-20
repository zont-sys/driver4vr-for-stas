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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::filesystem::path recording_directory;
    std::filesystem::path report_directory{"recording-reports"};
    std::uint16_t min_depth_mm{500};
    std::uint16_t max_depth_mm{4500};
    double fps{30.0};
    bool export_report_only{false};
};

struct ReportStats {
    std::size_t frames{};
    std::size_t person_found{};
    std::size_t head_observed{};
    std::size_t head_available{};
    std::size_t two_hands{};
    std::size_t head_profile{};
    std::vector<std::string> person_lost_frames;
};

void write_hand_columns(std::ostream& output,
                        const std::vector<driver4vr::AnchorCandidate>& hands,
                        std::size_t index) {
    if (hands.size() <= index) {
        output << ",,,,,,";
        return;
    }
    const auto& hand = hands[index];
    output << ',' << hand.center_x_px
           << ',' << hand.center_y_px
           << ',' << hand.position_m.x
           << ',' << hand.position_m.y
           << ',' << hand.position_m.z
           << ',' << hand.confidence;
}

ReportStats export_full_report(
    const std::filesystem::path& recording_directory,
    const std::filesystem::path& reports_root,
    const driver4vr::CameraIntrinsics& intrinsics) {
    driver4vr::PgmSequenceSource sequence(recording_directory);
    driver4vr::DepthTrackingPipeline pipeline;

    const auto output_directory = reports_root / sequence.directory().filename();
    std::filesystem::create_directories(output_directory);
    const auto csv_path = output_directory / "frame-report.csv";
    const auto summary_path = output_directory / "summary.md";

    std::ofstream csv(csv_path, std::ios::trunc);
    if (!csv) {
        throw std::runtime_error("Cannot create report file: " + csv_path.string());
    }
    csv << "frame_number,filename,source_frame,sensor_timestamp_ms,arrival_monotonic_ns,"
           "person_found,body_area,body_bounds_valid,body_min_x_px,body_min_y_px,"
           "body_max_x_px,body_max_y_px,floor_geometry_valid,scene_plane_count,"
           "body_width_mm,body_height_mm,body_depth_mm,head_state,head_x_m,head_y_m,"
           "head_z_m,head_confidence,head_profile_used,head_profile_stage,"
           "hand_candidates,hand0_x_px,hand0_y_px,hand0_x_m,hand0_y_m,hand0_z_m,"
           "hand0_confidence,hand1_x_px,hand1_y_px,hand1_x_m,hand1_y_m,hand1_z_m,"
           "hand1_confidence\n";
    csv << std::fixed << std::setprecision(4);

    ReportStats stats;
    driver4vr::TimestampNs last_timestamp_ns = 0;
    while (auto frame = sequence.next()) {
        const auto metadata = sequence.current_metadata();
        driver4vr::TimestampNs timestamp_ns = 0;
        if (metadata && metadata->arrival_monotonic_ns > last_timestamp_ns) {
            timestamp_ns = metadata->arrival_monotonic_ns;
        }
        if (timestamp_ns <= last_timestamp_ns) {
            timestamp_ns = last_timestamp_ns + 33'333'333ULL;
        }
        last_timestamp_ns = timestamp_ns;

        const auto result = pipeline.process(*frame, intrinsics, timestamp_ns);
        const auto filename = sequence.current_path().filename().string();
        ++stats.frames;
        if (result.body_found) {
            ++stats.person_found;
        } else {
            stats.person_lost_frames.push_back(filename);
        }
        if (result.head.position.state == driver4vr::TrackingState::Observed) {
            ++stats.head_observed;
        }
        if (result.head.position.state != driver4vr::TrackingState::Lost) {
            ++stats.head_available;
        }
        if (result.hand_candidates.size() == 2U) {
            ++stats.two_hands;
        }
        if (result.head_profile_used) {
            ++stats.head_profile;
        }

        csv << stats.frames << ',' << filename << ',';
        if (metadata) {
            csv << metadata->frame_index << ',' << metadata->sensor_timestamp_ms
                << ',' << metadata->arrival_monotonic_ns;
        } else {
            csv << ",,";
        }
        csv << ',' << (result.body_found ? "true" : "false")
            << ',' << result.body_area
            << ',' << (result.body_bounds_valid ? "true" : "false")
            << ',';
        if (result.body_bounds_valid) {
            csv << result.body_min_x_px << ',' << result.body_min_y_px << ','
                << result.body_max_x_px << ',' << result.body_max_y_px;
        } else {
            csv << ",,,";
        }
        csv << ',' << (result.floor_geometry_valid ? "true" : "false")
            << ',' << result.scene_plane_count << ',';
        if (result.body_size_valid) {
            csv << result.body_width_mm << ',' << result.body_height_mm << ','
                << result.body_depth_mm;
        } else {
            csv << ",,";
        }
        csv << ',' << driver4vr::to_string(result.head.position.state)
            << ',' << result.head.position.position_m.x
            << ',' << result.head.position.position_m.y
            << ',' << result.head.position.position_m.z
            << ',' << result.head.position.position_confidence
            << ',' << (result.head_profile_used ? "true" : "false")
            << ',' << result.head_profile_stage
            << ',' << result.hand_candidates.size();
        write_hand_columns(csv, result.hand_candidates, 0);
        write_hand_columns(csv, result.hand_candidates, 1);
        csv << '\n';

        if (!csv) {
            throw std::runtime_error("Failed while writing frame report: " + csv_path.string());
        }
    }
    csv.close();
    if (!csv) {
        throw std::runtime_error("Failed while closing frame report: " + csv_path.string());
    }

    const double body_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.person_found) / static_cast<double>(stats.frames);
    const double head_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.head_available) / static_cast<double>(stats.frames);
    const double head_observed_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.head_observed) / static_cast<double>(stats.frames);
    const double hands_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.two_hands) / static_cast<double>(stats.frames);
    const double profile_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.head_profile) / static_cast<double>(stats.frames);

    std::ofstream summary(summary_path, std::ios::trunc);
    if (!summary) {
        throw std::runtime_error("Cannot create report summary: " + summary_path.string());
    }
    summary << "# Kinect recording analysis\n\n"
            << "- Recording: " << sequence.directory().string() << "\n"
            << "- Frames processed: **" << stats.frames << "**\n"
            << "- Person detections: **" << stats.person_found << '/' << stats.frames
            << " (" << std::fixed << std::setprecision(2) << body_rate << "%)**\n"
            << "- Head available (observed or predicted): " << stats.head_available
            << '/' << stats.frames << " (" << head_rate << "%)\n"
            << "- Head observed on current frame: " << stats.head_observed
            << '/' << stats.frames << " (" << head_observed_rate << "%)\n"
            << "- Frames with two hand proposals: " << stats.two_hands
            << '/' << stats.frames << " (" << hands_rate << "%)\n"
            << "- Frames using 3D head profile: " << stats.head_profile
            << '/' << stats.frames << " (" << profile_rate << "%)\n\n"
            << "## Frames where a person was not selected\n\n";
    if (stats.person_lost_frames.empty()) {
        summary << "None.\n";
    } else {
        for (const auto& filename : stats.person_lost_frames) {
            summary << "- " << filename << "\n";
        }
    }
    summary << "\n## Interpretation\n\n"
            << "- person_found is the current-frame detector result, not a predicted person track.\n"
            << "- head_state distinguishes observed, predicted and lost head positions.\n"
            << "- Hand columns are unordered geometric proposals H1/H2; they are not anatomical LEFT/RIGHT labels.\n"
            << "- Person size columns are populated only when floor-relative 3D geometry is valid.\n"
            << "- Two hand proposals do not by themselves prove accurate palm-centre localization.\n\n"
            << "Detailed data for every frame: frame-report.csv.\n";
    summary.close();
    if (!summary) {
        throw std::runtime_error("Failed while writing report summary: " + summary_path.string());
    }

    std::cout << "Full report exported:\n  " << csv_path << "\n  " << summary_path << '\n';
    return stats;
}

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
                  << "Controls: SPACE play/pause, N next, R restart, +/- speed, O overlay, E export full report, Q/Esc quit.\n";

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
                    status_message_ = "End of recording";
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
            } else if (key == 'e' || key == 'E') {
                export_report();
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
        status_message_.clear();
        if (!advance_frame()) {
            throw std::runtime_error("Could not restart recording.");
        }
    }

    void export_report() {
        playing_ = false;
        status_message_ = "Exporting full report for every frame...";
        render_frame();
        (void)cv::waitKey(1);
        try {
            const auto stats = export_full_report(
                sequence_.directory(), options_.report_directory, intrinsics_);
            std::ostringstream message;
            message << "Report saved: " << options_.report_directory.string()
                    << " (" << stats.frames << " frames)";
            status_message_ = message.str();
        } catch (const std::exception& error) {
            status_message_ = std::string("Report export failed: ") + error.what();
            std::cerr << status_message_ << '\n';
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
                    const std::string label =
                        tracking_output_.head.position.state == driver4vr::TrackingState::Predicted
                            ? "HEAD ?" : "HEAD";
                    cv::putText(image, label, center + cv::Point(12, -8),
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
        line2 << "Head: " << driver4vr::to_string(tracking_output_.head.position.state)
              << "   Hand proposals: " << tracking_output_.hand_candidates.size()
              << "   Head profile: "
              << (tracking_output_.head_profile_used ? "3D" : "fallback")
              << " (stage " << tracking_output_.head_profile_stage << ')';
        cv::putText(color, line2.str(), cv::Point(10, 44),
                    cv::FONT_HERSHEY_SIMPLEX, 0.40,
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

        if (!status_message_.empty()) {
            cv::putText(color, status_message_, cv::Point(10, 112),
                        cv::FONT_HERSHEY_SIMPLEX, 0.38,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }

        cv::putText(color,
                    "SPACE play/pause | N next | R restart | +/- speed | O overlay | E report | Q quit",
                    cv::Point(10, color.rows - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.36,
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
    std::string status_message_;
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
            "Usage: driver4vr_recording_viewer <recording-directory> [--min-mm N] [--max-mm N] [--fps N] [--report-dir PATH]");
    }

    Options options;
    int first_option = 2;
    if (std::string(argv[1]) == "--export-report-only") {
        if (argc < 3) {
            throw std::invalid_argument(
                "Usage: driver4vr_recording_viewer --export-report-only <recording-directory> [--report-dir PATH]");
        }
        options.export_report_only = true;
        options.recording_directory = argv[2];
        first_option = 3;
    } else {
        options.recording_directory = argv[1];
    }
    for (int i = first_option; i < argc; ++i) {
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
        } else if (argument == "--report-dir") {
            options.report_directory = value;
            if (options.report_directory.empty()) {
                throw std::invalid_argument("--report-dir cannot be empty");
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
        const auto options = parse_options(argc, argv);
        if (options.export_report_only) {
            driver4vr::PgmSequenceSource sequence(options.recording_directory);
            const auto calibration = sequence.directory() / "camera_intrinsics.txt";
            if (!std::filesystem::exists(calibration)) {
                throw std::runtime_error(
                    "Recording has no camera_intrinsics.txt. Report export requires saved Kinect calibration.");
            }
            const auto intrinsics = driver4vr::load_camera_intrinsics(calibration);
            (void)export_full_report(
                sequence.directory(), options.report_directory, intrinsics);
            return 0;
        }
        RecordingViewer viewer(options);
        return viewer.run();
    } catch (const std::exception& error) {
        std::cerr << "Recording viewer error: " << error.what() << '\n';
        return 1;
    }
}
