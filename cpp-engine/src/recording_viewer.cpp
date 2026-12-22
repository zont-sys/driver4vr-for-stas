#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/csv_row.hpp"
#include "driver4vr/depth_tracking_pipeline.hpp"
#include "driver4vr/pgm_sequence.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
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
    bool onlykinect_trace{false};
    bool robust_depth{false};
    std::filesystem::path annotation_file;
};

struct LandmarkAnnotation {
    std::size_t frame_number{};
    std::string filename;
    std::string landmark;
    bool visible{true};
    float x_px{};
    float y_px{};
    std::optional<std::uint16_t> depth_mm;
    std::optional<float> x_m;
    std::optional<float> y_m;
    std::optional<float> z_m;
};

struct HeadPoseAnnotation {
    std::size_t frame_number{};
    std::string filename;
    float yaw_deg{};
    float pitch_deg{};
    float roll_deg{};
};

const std::vector<std::string>& hand_landmark_names() {
    static const std::vector<std::string> names{
        "wrist",
        "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
        "index_mcp", "index_pip", "index_dip", "index_tip",
        "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
        "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
        "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"
    };
    return names;
}

struct ReportStats {
    std::size_t frames{};
    std::size_t person_found{};
    std::size_t head_observed{};
    std::size_t head_available{};
    std::size_t two_hands{};
    std::size_t head_profile{};
    std::size_t upper_body_frames{};
    std::size_t anatomical_side_frames{};
    std::size_t upstream_detected_frames{};
    std::size_t upstream_segmented_frames{};
    std::size_t upstream_skeleton_frames{};
    std::size_t total_tracked_joints{};
    std::size_t total_inferred_joints{};
    double onlykinect_ms_total{};
    double anchor_detector_ms_total{};
    double onlykinect_conversion_ms_total{};
    double onlykinect_detector_ms_total{};
    double onlykinect_estimator_ms_total{};
    double onlykinect_total_ms_total{};
    double pipeline_total_ms_total{};
    std::vector<std::string> person_lost_frames;
};

void write_joint_columns(std::ostream& output, const driver4vr::TrackedJoint& joint) {
    const auto& point = joint.point;
    output << ',' << driver4vr::to_string(point.state)
           << ',' << point.position_m.x
           << ',' << point.position_m.y
           << ',' << point.position_m.z
           << ',' << point.position_confidence;
}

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

class ReportStage {
public:
    ReportStage(const std::filesystem::path& output, bool with_trace)
        : directory_(output / ".driver4vr-report-stage") {
        const auto add = [&](const char* name) {
            files_.push_back(File{directory_ / name, output / name,
                                  directory_ / (std::string("backup-") + name)});
        };
        add("frame-report.csv");
        add("summary.md");
        if (with_trace) add("onlykinect-trace.jsonl");
        if (!std::filesystem::create_directory(directory_)) {
            throw std::runtime_error("Report staging directory already exists: " + directory_.string());
        }
    }

    ReportStage(const ReportStage&) = delete;
    ReportStage& operator=(const ReportStage&) = delete;
    ~ReportStage() {
        if (preserve_) return;
        std::error_code ignored;
        for (const auto& file : files_) {
            std::filesystem::remove(file.staged, ignored);
            if (file.backed_up) std::filesystem::remove(file.backup, ignored);
        }
        std::filesystem::remove(directory_, ignored);
    }

    const std::filesystem::path& directory() const noexcept { return directory_; }

    void publish() {
        namespace fs = std::filesystem;
        // Preflight all destinations before replacing any files.
        for (auto& file : files_) {
            const auto current = fs::symlink_status(file.destination);
            if (fs::exists(current) && !fs::is_regular_file(current)) {
                throw std::runtime_error("Cannot replace non-regular report file: " +
                                         file.destination.string());
            }
            file.had_destination = fs::exists(current);
        }
        try {
            for (auto& file : files_) {
                if (file.had_destination) {
                    fs::rename(file.destination, file.backup);
                    file.backed_up = true;
                }
                fs::rename(file.staged, file.destination);
                file.installed = true;
            }
        } catch (const fs::filesystem_error& error) {
            for (auto file = files_.rbegin(); file != files_.rend(); ++file) {
                std::error_code ec;
                if (file->installed) fs::remove(file->destination, ec);
                if (!ec && file->backed_up) fs::rename(file->backup, file->destination, ec);
                if (ec) preserve_ = true;
            }
            if (preserve_) {
                throw std::runtime_error(std::string(error.what()) +
                    "; report rollback incomplete, staged files preserved in " + directory_.string());
            }
            throw;
        }
    }

private:
    struct File {
        std::filesystem::path staged;
        std::filesystem::path destination;
        std::filesystem::path backup;
        bool had_destination{};
        bool backed_up{};
        bool installed{};
    };
    std::filesystem::path directory_;
    std::vector<File> files_;
    bool preserve_{};
};

driver4vr::DepthTrackingConfig tracking_config(bool robust_depth) {
    driver4vr::DepthTrackingConfig config;
    config.detection.segmentation.robust_3d_sampling = robust_depth;
    return config;
}

ReportStats export_full_report(
    const std::filesystem::path& recording_directory,
    const std::filesystem::path& reports_root,
    const driver4vr::CameraIntrinsics& intrinsics,
    bool onlykinect_trace,
    bool robust_depth) {
    driver4vr::PgmSequenceSource sequence(recording_directory);
    driver4vr::DepthTrackingPipeline pipeline(tracking_config(robust_depth));

    const auto output_directory = reports_root / sequence.directory().filename();
    std::filesystem::create_directories(output_directory);
    ReportStage stage(output_directory, onlykinect_trace);
    const auto csv_path = stage.directory() / "frame-report.csv";
    const auto summary_path = stage.directory() / "summary.md";
    const auto trace_path = stage.directory() / "onlykinect-trace.jsonl";

    std::ofstream trace;
    if (onlykinect_trace) {
        if (!pipeline.set_onlykinect_trace_enabled(true)) {
            throw std::runtime_error(
                "OnlyKinect trace is not compiled in. Reconfigure with "
                "-DDRIVER4VR_ENABLE_ONLYKINECT_TRACE=ON.");
        }
        trace.open(trace_path, std::ios::trunc);
        if (!trace) {
            throw std::runtime_error("Cannot create OnlyKinect trace: " + trace_path.string());
        }
    }

    std::ofstream csv(csv_path, std::ios::trunc);
    if (!csv) {
        throw std::runtime_error("Cannot create report file: " + csv_path.string());
    }
    csv << "frame_number,filename,source_frame,sensor_timestamp_ticks,arrival_monotonic_ns,"
           "person_found,body_area,body_bounds_valid,body_min_x_px,body_min_y_px,"
           "body_max_x_px,body_max_y_px,floor_geometry_valid,scene_plane_count,"
           "body_width_mm,body_height_mm,body_depth_mm,head_state,head_x_m,head_y_m,"
           "head_z_m,head_confidence,head_profile_used,head_profile_stage,"
           "hand_candidates,hand0_x_px,hand0_y_px,hand0_x_m,hand0_y_m,hand0_z_m,"
           "hand0_confidence,hand1_x_px,hand1_y_px,hand1_x_m,hand1_y_m,hand1_z_m,"
           "hand1_confidence,upper_skeleton_valid,upstream_person_id,tracked_joints,"
           "inferred_joints,mean_joint_confidence,onlykinect_quality,onlykinect_ms,"
           "depth_anchor_detector_ms,onlykinect_input_conversion_ms,onlykinect_detector_ms,"
           "onlykinect_estimator_ms,onlykinect_total_ms,pipeline_total_ms,"
           "upstream_detected_people,upstream_segmented_people,upstream_skeleton_count,selected_person_iou,"
           "spine_base_state,spine_base_x,spine_base_y,spine_base_z,spine_base_confidence,"
           "spine_mid_state,spine_mid_x,spine_mid_y,spine_mid_z,spine_mid_confidence,"
           "spine_shoulder_state,spine_shoulder_x,spine_shoulder_y,spine_shoulder_z,spine_shoulder_confidence,"
           "neck_state,neck_x,neck_y,neck_z,neck_confidence,"
           "left_shoulder_state,left_shoulder_x,left_shoulder_y,left_shoulder_z,left_shoulder_confidence,"
           "left_elbow_state,left_elbow_x,left_elbow_y,left_elbow_z,left_elbow_confidence,"
           "left_wrist_state,left_wrist_x,left_wrist_y,left_wrist_z,left_wrist_confidence,"
           "left_hand_state,left_hand_x,left_hand_y,left_hand_z,left_hand_confidence,"
           "left_hand_tip_state,left_hand_tip_x,left_hand_tip_y,left_hand_tip_z,left_hand_tip_confidence,"
           "left_thumb_state,left_thumb_x,left_thumb_y,left_thumb_z,left_thumb_confidence,"
           "right_shoulder_state,right_shoulder_x,right_shoulder_y,right_shoulder_z,right_shoulder_confidence,"
           "right_elbow_state,right_elbow_x,right_elbow_y,right_elbow_z,right_elbow_confidence,"
           "right_wrist_state,right_wrist_x,right_wrist_y,right_wrist_z,right_wrist_confidence,"
           "right_hand_state,right_hand_x,right_hand_y,right_hand_z,right_hand_confidence,"
           "right_hand_tip_state,right_hand_tip_x,right_hand_tip_y,right_hand_tip_z,right_hand_tip_confidence,"
           "right_thumb_state,right_thumb_x,right_thumb_y,right_thumb_z,right_thumb_confidence\n";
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
        if (onlykinect_trace) {
            const std::string frame_trace = pipeline.take_onlykinect_trace();
            trace << "{\"frame\":" << stats.frames << ",\"trace\":";
            if (frame_trace.empty()) {
                trace << "null";
            } else {
                trace << frame_trace;
            }
            trace << "}\n";
            if (!trace) {
                throw std::runtime_error("Failed while writing OnlyKinect trace: " + trace_path.string());
            }
        }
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
        if (result.upper_body.upstream_detected_people > 0) ++stats.upstream_detected_frames;
        if (result.upper_body.upstream_segmented_people > 0) ++stats.upstream_segmented_frames;
        if (result.upper_body.upstream_skeleton_count > 0) ++stats.upstream_skeleton_frames;
        if (result.upper_body.valid) {
            ++stats.upper_body_frames;
            stats.total_tracked_joints += static_cast<std::size_t>(
                std::max(0, result.upper_body.tracked_joints));
            stats.total_inferred_joints += static_cast<std::size_t>(
                std::max(0, result.upper_body.inferred_joints));
        }
        if (result.upper_body.anatomical_sides_valid) {
            ++stats.anatomical_side_frames;
        }
        stats.onlykinect_ms_total += result.onlykinect_average_frame_ms;
        stats.anchor_detector_ms_total += result.depth_anchor_detector_ms;
        stats.onlykinect_conversion_ms_total += result.onlykinect_input_conversion_ms;
        stats.onlykinect_detector_ms_total += result.onlykinect_detector_ms;
        stats.onlykinect_estimator_ms_total += result.onlykinect_estimator_ms;
        stats.onlykinect_total_ms_total += result.onlykinect_total_ms;
        stats.pipeline_total_ms_total += result.pipeline_total_ms;

        csv << stats.frames << ',' << driver4vr::csv_field(filename) << ',';
        if (metadata) {
            csv << metadata->frame_index << ',' << metadata->sensor_timestamp_ticks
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
        csv << ',' << (result.upper_body.valid ? "true" : "false")
            << ',' << result.upper_body.upstream_person_id
            << ',' << result.upper_body.tracked_joints
            << ',' << result.upper_body.inferred_joints
            << ',' << result.upper_body.mean_confidence
            << ',' << result.onlykinect_quality_level
            << ',' << result.onlykinect_average_frame_ms
            << ',' << result.depth_anchor_detector_ms
            << ',' << result.onlykinect_input_conversion_ms
            << ',' << result.onlykinect_detector_ms
            << ',' << result.onlykinect_estimator_ms
            << ',' << result.onlykinect_total_ms
            << ',' << result.pipeline_total_ms
            << ',' << result.upper_body.upstream_detected_people
            << ',' << result.upper_body.upstream_segmented_people
            << ',' << result.upper_body.upstream_skeleton_count
            << ',' << result.upper_body.selected_person_iou;
        write_joint_columns(csv, result.upper_body.spine_base);
        write_joint_columns(csv, result.upper_body.spine_mid);
        write_joint_columns(csv, result.upper_body.spine_shoulder);
        write_joint_columns(csv, result.upper_body.neck);
        write_joint_columns(csv, result.upper_body.left_shoulder);
        write_joint_columns(csv, result.upper_body.left_elbow);
        write_joint_columns(csv, result.upper_body.left_wrist);
        write_joint_columns(csv, result.upper_body.left_hand);
        write_joint_columns(csv, result.upper_body.left_hand_tip);
        write_joint_columns(csv, result.upper_body.left_thumb);
        write_joint_columns(csv, result.upper_body.right_shoulder);
        write_joint_columns(csv, result.upper_body.right_elbow);
        write_joint_columns(csv, result.upper_body.right_wrist);
        write_joint_columns(csv, result.upper_body.right_hand);
        write_joint_columns(csv, result.upper_body.right_hand_tip);
        write_joint_columns(csv, result.upper_body.right_thumb);
        csv << '\n';

        if (!csv) {
            throw std::runtime_error("Failed while writing frame report: " + csv_path.string());
        }
    }
    csv.close();
    if (!csv) {
        throw std::runtime_error("Failed while closing frame report: " + csv_path.string());
    }
    if (onlykinect_trace) {
        trace.close();
        if (!trace) {
            throw std::runtime_error("Failed while closing OnlyKinect trace: " + trace_path.string());
        }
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
    const double skeleton_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.upper_body_frames) / static_cast<double>(stats.frames);
    const double anatomical_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.anatomical_side_frames) / static_cast<double>(stats.frames);
    const double mean_onlykinect_ms = stats.frames == 0 ? 0.0 :
        stats.onlykinect_ms_total / static_cast<double>(stats.frames);
    const double mean_anchor_detector_ms = stats.frames == 0 ? 0.0 :
        stats.anchor_detector_ms_total / static_cast<double>(stats.frames);
    const double mean_onlykinect_conversion_ms = stats.frames == 0 ? 0.0 :
        stats.onlykinect_conversion_ms_total / static_cast<double>(stats.frames);
    const double mean_onlykinect_detector_ms = stats.frames == 0 ? 0.0 :
        stats.onlykinect_detector_ms_total / static_cast<double>(stats.frames);
    const double mean_onlykinect_estimator_ms = stats.frames == 0 ? 0.0 :
        stats.onlykinect_estimator_ms_total / static_cast<double>(stats.frames);
    const double mean_onlykinect_total_ms = stats.frames == 0 ? 0.0 :
        stats.onlykinect_total_ms_total / static_cast<double>(stats.frames);
    const double mean_pipeline_total_ms = stats.frames == 0 ? 0.0 :
        stats.pipeline_total_ms_total / static_cast<double>(stats.frames);
    const double upstream_detected_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.upstream_detected_frames) / static_cast<double>(stats.frames);
    const double upstream_segmented_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.upstream_segmented_frames) / static_cast<double>(stats.frames);
    const double upstream_skeleton_rate = stats.frames == 0 ? 0.0 :
        100.0 * static_cast<double>(stats.upstream_skeleton_frames) / static_cast<double>(stats.frames);
    const double mean_tracked_joints = stats.upper_body_frames == 0 ? 0.0 :
        static_cast<double>(stats.total_tracked_joints) /
        static_cast<double>(stats.upper_body_frames);
    const double mean_inferred_joints = stats.upper_body_frames == 0 ? 0.0 :
        static_cast<double>(stats.total_inferred_joints) /
        static_cast<double>(stats.upper_body_frames);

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
            << '/' << stats.frames << " (" << profile_rate << "%)\n"
            << "- OnlyKinect detector person tracks present: " << stats.upstream_detected_frames
            << '/' << stats.frames << " (" << upstream_detected_rate << "%)\n"
            << "- OnlyKinect body segmentation present: " << stats.upstream_segmented_frames
            << '/' << stats.frames << " (" << upstream_segmented_rate << "%)\n"
            << "- OnlyKinect skeleton estimator returned a skeleton: " << stats.upstream_skeleton_frames
            << '/' << stats.frames << " (" << upstream_skeleton_rate << "%)\n"
            << "- OnlyKinect upper-body skeletons valid: " << stats.upper_body_frames
            << '/' << stats.frames << " (" << skeleton_rate << "%)\n"
            << "- Frames with stable anatomical arm chains: " << stats.anatomical_side_frames
            << '/' << stats.frames << " (" << anatomical_rate << "%)\n"
            << "- Mean OnlyKinect estimator rolling average (legacy diagnostic): " << mean_onlykinect_ms << " ms/frame\n"
            << "- Mean Driver4VR depth-anchor detector time: " << mean_anchor_detector_ms << " ms/frame\n"
            << "- Mean OnlyKinect input conversion time: " << mean_onlykinect_conversion_ms << " ms/frame\n"
            << "- Mean OnlyKinect full-frame detector time: " << mean_onlykinect_detector_ms << " ms/frame\n"
            << "- Mean OnlyKinect estimator time (measured per frame): " << mean_onlykinect_estimator_ms << " ms/frame\n"
            << "- Mean complete OnlyKinect adapter time: " << mean_onlykinect_total_ms << " ms/frame\n"
            << "- Mean complete tracking pipeline time: " << mean_pipeline_total_ms << " ms/frame\n"
            << "- Mean tracked / inferred joints when skeleton is valid: "
            << mean_tracked_joints << " / " << mean_inferred_joints << "\n";
    if (onlykinect_trace) {
        summary << "- Detailed OnlyKinect trace: `" << trace_path.filename().string() << "`\n";
    }
    summary << "\n## Frames where a person was not selected\n\n";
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
            << "- Two hand proposals do not by themselves prove accurate palm-centre localization.\n"
            << "- OnlyKinect joints marked observed are depth-supported; inferred joints are estimates, not measured ground truth.\n"
            << "- The estimator runs CPU-only with the optional CUDA path disabled.\n\n"
            << "Detailed per-joint data for every frame: frame-report.csv.\n";
    summary.close();
    if (!summary) {
        throw std::runtime_error("Failed while writing report summary: " + summary_path.string());
    }

    stage.publish();
    std::cout << "Full report exported:\n  " << output_directory / csv_path.filename()
              << "\n  " << output_directory / summary_path.filename() << '\n';
    return stats;
}

class RecordingViewer {
public:
    explicit RecordingViewer(Options options)
        : options_(std::move(options)), sequence_(options_.recording_directory),
          tracking_pipeline_(tracking_config(options_.robust_depth)) {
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
        annotation_file_ = options_.annotation_file.empty()
            ? sequence_.directory() / "landmarks.csv"
            : options_.annotation_file;
        head_pose_file_ = sequence_.directory() / "head_pose.csv";
        if (!advance_frame()) {
            throw std::runtime_error("Recording contains no readable depth frames.");
        }
        load_annotations();
        load_head_pose_annotations();
    }

    int run() {
        // A normal window can be resized/maximized by the desktop window manager.
        // HighGUI mouse callbacks report image-space coordinates, so annotation
        // remains aligned with the native depth frame at every window size.
        cv::namedWindow(
            window_name_,
            cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
        cv::resizeWindow(window_name_, 960, 720);
        cv::setMouseCallback(window_name_, mouse_callback, this);

        std::cout << "Offline Kinect recording viewer\n"
                  << "Recording: " << sequence_.directory().string() << '\n'
                  << "Frames: " << sequence_.frame_count() << '\n'
                  << "Landmarks: " << annotation_file_.string() << '\n'
                  << "Controls: SPACE play/pause, N next, R restart, +/- speed, O overlay, "
                     "A annotate, F fullscreen, E export report, Q/Esc quit.\n";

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
            if (redraw_requested_) {
                dirty = true;
                redraw_requested_ = false;
            }
            if (key == 27 || key == 'q' || key == 'Q') {
                running = false;
            } else if (key == 'm' || key == 'M') {
                head_pose_mode_ = !head_pose_mode_;
                if (head_pose_mode_) {
                    annotation_mode_ = true;
                    playing_ = false;
                    annotate_head_ = true;
                    status_message_ = "HEAD POSE: Y=yaw P=pitch R=roll [ ]=-/+5deg C=clear";
                } else {
                    status_message_ = "Head pose annotation disabled";
                }
                dirty = true;
            } else if (head_pose_mode_ && (key == 'y' || key == 'Y')) {
                active_pose_axis_ = 0;
                status_message_ = "Selected yaw";
                dirty = true;
            } else if (head_pose_mode_ && (key == 'p' || key == 'P')) {
                active_pose_axis_ = 1;
                status_message_ = "Selected pitch";
                dirty = true;
            } else if (head_pose_mode_ && (key == 'r' || key == 'R')) {
                active_pose_axis_ = 2;
                status_message_ = "Selected roll";
                dirty = true;
            } else if (head_pose_mode_ && key == '[') {
                adjust_current_head_pose(-5.0F);
                dirty = true;
            } else if (head_pose_mode_ && key == ']') {
                adjust_current_head_pose(5.0F);
                dirty = true;
            } else if (head_pose_mode_ && key == '0') {
                (void)ensure_current_head_pose();
                try {
                    save_head_pose_annotations();
                    status_message_ = "Saved current head pose values";
                } catch (const std::exception& error) {
                    status_message_ = std::string("Head pose save failed: ") + error.what();
                }
                dirty = true;
            } else if (head_pose_mode_ && (key == 'c' || key == 'C')) {
                clear_current_head_pose();
                dirty = true;
            } else if (key == 'f' || key == 'F') {
                const double fullscreen = cv::getWindowProperty(
                    window_name_, cv::WND_PROP_FULLSCREEN);
                const bool is_fullscreen =
                    fullscreen >= static_cast<double>(cv::WINDOW_FULLSCREEN);
                cv::setWindowProperty(
                    window_name_,
                    cv::WND_PROP_FULLSCREEN,
                    is_fullscreen ? cv::WINDOW_NORMAL : cv::WINDOW_FULLSCREEN);
                dirty = true;
            } else if (key == ' ') {
                playing_ = !playing_;
                next_frame_at = Clock::now() +
                    std::chrono::duration_cast<Clock::duration>(frame_interval());
                dirty = true;
            } else if (key == 'n' || key == 'N') {
                playing_ = false;
                dirty = advance_frame();
            } else if (!head_pose_mode_ && (key == 'r' || key == 'R')) {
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
            } else if (key == 'd' || key == 'D') {
                show_raw_hands_ = !show_raw_hands_;
                dirty = true;
            } else if (key == 'a' || key == 'A') {
                annotation_mode_ = !annotation_mode_;
                if (annotation_mode_) {
                    playing_ = false;
                    status_message_ = "Annotation mode: click a point to save it";
                } else {
                    status_message_ = "Annotation mode disabled";
                }
                dirty = true;
            } else if (key == 'h' || key == 'H') {
                head_pose_mode_ = false;
                annotate_head_ = true;
                dirty = true;
            } else if (key == 'l' || key == 'L') {
                head_pose_mode_ = false;
                annotate_head_ = false;
                active_hand_side_ = "left";
                dirty = true;
            } else if (key == 't' || key == 'T') {
                head_pose_mode_ = false;
                annotate_head_ = false;
                active_hand_side_ = "right";
                dirty = true;
            } else if (key == 9) {
                head_pose_mode_ = false;
                annotate_head_ = false;
                active_hand_side_ = active_hand_side_ == "left" ? "right" : "left";
                dirty = true;
            } else if (key == '[') {
                annotate_head_ = false;
                if (active_joint_index_ > 0U) {
                    --active_joint_index_;
                }
                dirty = true;
            } else if (key == ']') {
                annotate_head_ = false;
                active_joint_index_ = std::min(
                    active_joint_index_ + 1U, hand_landmark_names().size() - 1U);
                dirty = true;
            } else if (key >= '0' && key <= '9') {
                annotate_head_ = false;
                active_joint_index_ = std::min(
                    static_cast<std::size_t>(key - '0'), hand_landmark_names().size() - 1U);
                dirty = true;
            } else if (key == 'i' || key == 'I') {
                mark_active_occluded();
                dirty = true;
            } else if (key == 'c' || key == 'C') {
                clear_active_annotation();
                dirty = true;
            } else if (key == 's' || key == 'S') {
                if (annotation_mode_) {
                    try {
                        save_annotations();
                        save_head_pose_annotations();
                        status_message_ = "Landmarks and head poses saved";
                    } catch (const std::exception& error) {
                        status_message_ = std::string("Landmark save failed: ") + error.what();
                    }
                    dirty = true;
                }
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

    static void mouse_callback(int event, int x, int y, int, void* userdata) {
        if (event != cv::EVENT_LBUTTONDOWN || userdata == nullptr) {
            return;
        }
        auto* self = static_cast<RecordingViewer*>(userdata);
        self->handle_annotation_click(x, y);
    }

    std::string active_landmark_name() const {
        if (annotate_head_) {
            return "head_center";
        }
        return active_hand_side_ + "_" + hand_landmark_names()[active_joint_index_];
    }

    std::optional<std::uint16_t> sample_depth(std::size_t x, std::size_t y) const {
        std::vector<std::uint16_t> samples;
        const auto min_x = x > 3U ? x - 3U : 0U;
        const auto min_y = y > 3U ? y - 3U : 0U;
        const auto max_x = std::min(x + 3U, latest_frame_.width - 1U);
        const auto max_y = std::min(y + 3U, latest_frame_.height - 1U);
        for (std::size_t py = min_y; py <= max_y; ++py) {
            for (std::size_t px = min_x; px <= max_x; ++px) {
                const auto value = latest_frame_.depth_mm[py * latest_frame_.width + px];
                if (value >= options_.min_depth_mm && value <= options_.max_depth_mm) {
                    samples.push_back(value);
                }
            }
        }
        if (samples.empty()) {
            return std::nullopt;
        }
        const auto middle = samples.begin() +
            static_cast<std::ptrdiff_t>(samples.size() / 2U);
        std::nth_element(samples.begin(), middle, samples.end());
        return *middle;
    }

    void handle_annotation_click(int x, int y) {
        if (!annotation_mode_ || !latest_frame_.valid()) {
            return;
        }
        if (x < 0 || y < 0 ||
            x >= static_cast<int>(latest_frame_.width) ||
            y >= static_cast<int>(latest_frame_.height)) {
            return;
        }

        LandmarkAnnotation annotation;
        annotation.frame_number = sequence_.frames_read();
        annotation.filename = sequence_.current_path().filename().string();
        annotation.landmark = active_landmark_name();
        annotation.visible = true;
        annotation.x_px = static_cast<float>(x);
        annotation.y_px = static_cast<float>(y);
        annotation.depth_mm = sample_depth(
            static_cast<std::size_t>(x), static_cast<std::size_t>(y));
        if (annotation.depth_mm && intrinsics_.fx > 0.0F && intrinsics_.fy > 0.0F) {
            const float z = static_cast<float>(*annotation.depth_mm) / 1000.0F;
            annotation.x_m = (annotation.x_px - intrinsics_.cx) * z / intrinsics_.fx;
            annotation.y_m = (annotation.y_px - intrinsics_.cy) * z / intrinsics_.fy;
            annotation.z_m = z;
        }

        annotations_[{annotation.filename, annotation.landmark}] = annotation;
        try {
            save_annotations();
            status_message_ = "Saved " + annotation.landmark;
        } catch (const std::exception& error) {
            status_message_ = std::string("Landmark save failed: ") + error.what();
            std::cerr << status_message_ << '\n';
        }
        redraw_requested_ = true;
    }

    void mark_active_occluded() {
        if (!annotation_mode_) {
            return;
        }
        LandmarkAnnotation annotation;
        annotation.frame_number = sequence_.frames_read();
        annotation.filename = sequence_.current_path().filename().string();
        annotation.landmark = active_landmark_name();
        annotation.visible = false;
        annotations_[{annotation.filename, annotation.landmark}] = annotation;
        try {
            save_annotations();
            status_message_ = "Marked occluded: " + annotation.landmark;
        } catch (const std::exception& error) {
            status_message_ = std::string("Landmark save failed: ") + error.what();
        }
    }

    void clear_active_annotation() {
        if (!annotation_mode_) {
            return;
        }
        const auto filename = sequence_.current_path().filename().string();
        annotations_.erase({filename, active_landmark_name()});
        try {
            save_annotations();
            status_message_ = "Cleared " + active_landmark_name();
        } catch (const std::exception& error) {
            status_message_ = std::string("Landmark save failed: ") + error.what();
        }
    }

    void load_head_pose_annotations() {
        if (!std::filesystem::exists(head_pose_file_)) {
            return;
        }
        std::ifstream input(head_pose_file_);
        if (!input) {
            throw std::runtime_error("Cannot open head pose file: " + head_pose_file_.string());
        }
        std::string line;
        const std::string expected_header =
            "frame_number,filename,yaw_deg,pitch_deg,roll_deg";
        if (std::getline(input, line) && !line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!input || line != expected_header) {
            throw std::runtime_error("Unsupported head pose CSV header: " + head_pose_file_.string());
        }
        std::size_t line_number = 1U;
        while (std::getline(input, line)) {
            ++line_number;
            if (line.empty()) continue;
            const auto row = driver4vr::parse_csv_row(line);
            if (!row || row->size() != 5U) {
                throw std::runtime_error("Malformed head pose row at line " +
                                         std::to_string(line_number));
            }
            const auto& fields = *row;
            HeadPoseAnnotation pose;
            try {
                pose.frame_number = static_cast<std::size_t>(std::stoull(fields[0]));
                pose.filename = fields[1];
                pose.yaw_deg = std::stof(fields[2]);
                pose.pitch_deg = std::stof(fields[3]);
                pose.roll_deg = std::stof(fields[4]);
                if (pose.frame_number < 1U || pose.filename.empty() ||
                    std::filesystem::path(pose.filename).filename() != pose.filename ||
                    !std::isfinite(pose.yaw_deg) || !std::isfinite(pose.pitch_deg) ||
                    !std::isfinite(pose.roll_deg) || std::fabs(pose.yaw_deg) > 180.0F ||
                    std::fabs(pose.pitch_deg) > 180.0F || std::fabs(pose.roll_deg) > 180.0F) {
                    throw std::invalid_argument("invalid frame or Euler angle");
                }
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid head pose annotation at line " +
                                         std::to_string(line_number));
            }
            if (!head_pose_annotations_.emplace(pose.filename, pose).second) {
                throw std::runtime_error("Duplicate head pose frame: " + pose.filename);
            }
        }
    }

    HeadPoseAnnotation& ensure_current_head_pose() {
        const auto filename = sequence_.current_path().filename().string();
        auto [found, inserted] = head_pose_annotations_.try_emplace(filename);
        if (inserted) {
            found->second.frame_number = sequence_.frames_read();
            found->second.filename = filename;
        }
        return found->second;
    }

    void adjust_current_head_pose(float delta_degrees) {
        if (!head_pose_mode_) return;
        HeadPoseAnnotation& pose = ensure_current_head_pose();
        float* value = active_pose_axis_ == 0 ? &pose.yaw_deg
                    : active_pose_axis_ == 1 ? &pose.pitch_deg : &pose.roll_deg;
        *value += delta_degrees;
        while (*value > 180.0F) *value -= 360.0F;
        while (*value < -180.0F) *value += 360.0F;
        try {
            save_head_pose_annotations();
            const char* axis = active_pose_axis_ == 0 ? "yaw"
                             : active_pose_axis_ == 1 ? "pitch" : "roll";
            std::ostringstream message;
            message << axis << " " << std::fixed << std::setprecision(1) << *value << " deg";
            status_message_ = message.str();
        } catch (const std::exception& error) {
            status_message_ = std::string("Head pose save failed: ") + error.what();
        }
    }

    void clear_current_head_pose() {
        const auto filename = sequence_.current_path().filename().string();
        head_pose_annotations_.erase(filename);
        try {
            save_head_pose_annotations();
            status_message_ = "Cleared head pose for " + filename;
        } catch (const std::exception& error) {
            status_message_ = std::string("Head pose save failed: ") + error.what();
        }
    }

    void save_head_pose_annotations() const {
        if (!head_pose_file_.parent_path().empty()) {
            std::filesystem::create_directories(head_pose_file_.parent_path());
        }
        const auto temporary_path = head_pose_file_.string() + ".tmp";
        std::ofstream output(temporary_path, std::ios::trunc);
        if (!output) {
            throw std::runtime_error("Cannot create head pose file: " + temporary_path);
        }
        output << "frame_number,filename,yaw_deg,pitch_deg,roll_deg\n";
        output << std::fixed << std::setprecision(2);
        for (const auto& entry : head_pose_annotations_) {
            const auto& pose = entry.second;
            output << pose.frame_number << ',' << driver4vr::csv_field(pose.filename) << ','
                   << pose.yaw_deg << ',' << pose.pitch_deg << ','
                   << pose.roll_deg << '\n';
        }
        output.flush();
        if (!output) {
            throw std::runtime_error("Failed while writing head pose annotations");
        }
        output.close();
        std::error_code error;
        std::filesystem::rename(temporary_path, head_pose_file_, error);
        if (error) {
            std::filesystem::remove(head_pose_file_, error);
            error.clear();
            std::filesystem::rename(temporary_path, head_pose_file_, error);
            if (error) {
                throw std::runtime_error("Cannot publish head pose annotations: " + error.message());
            }
        }
    }

    void load_annotations() {
        if (!std::filesystem::exists(annotation_file_)) {
            return;
        }
        std::ifstream input(annotation_file_);
        if (!input) {
            throw std::runtime_error("Cannot open landmark annotations: " + annotation_file_.string());
        }
        std::string line;
        const std::string expected_header =
            "frame_number,filename,landmark,visibility,x_px,y_px,depth_mm,x_m,y_m,z_m";
        if (std::getline(input, line) && !line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!input || line != expected_header) {
            throw std::runtime_error("Unsupported landmark annotation CSV header: " +
                                     annotation_file_.string());
        }
        std::size_t line_number = 1U;
        while (std::getline(input, line)) {
            ++line_number;
            if (line.empty()) {
                continue;
            }
            const auto row = driver4vr::parse_csv_row(line);
            if (!row || row->size() != 10U) {
                throw std::runtime_error("Malformed landmark row at line " +
                                         std::to_string(line_number));
            }
            const auto& fields = *row;
            LandmarkAnnotation annotation;
            try {
                annotation.frame_number = static_cast<std::size_t>(std::stoull(fields[0]));
                annotation.filename = fields[1];
                annotation.landmark = fields[2];
                if (annotation.filename.empty() || annotation.landmark.empty()) {
                    throw std::invalid_argument("empty filename or landmark");
                }
                if (fields[3] == "visible") {
                    annotation.visible = true;
                    annotation.x_px = std::stof(fields[4]);
                    annotation.y_px = std::stof(fields[5]);
                    if (!std::isfinite(annotation.x_px) || !std::isfinite(annotation.y_px) ||
                        annotation.x_px < 0.0F || annotation.y_px < 0.0F ||
                        annotation.x_px >= static_cast<float>(latest_frame_.width) ||
                        annotation.y_px >= static_cast<float>(latest_frame_.height)) {
                        throw std::invalid_argument("pixel coordinates outside the depth frame");
                    }
                    if (!fields[6].empty()) {
                        const auto depth = std::stoul(fields[6]);
                        if (depth > 10000UL) {
                            throw std::out_of_range("depth");
                        }
                        annotation.depth_mm = static_cast<std::uint16_t>(depth);
                    }
                    if (!fields[7].empty() && !fields[8].empty() && !fields[9].empty()) {
                        annotation.x_m = std::stof(fields[7]);
                        annotation.y_m = std::stof(fields[8]);
                        annotation.z_m = std::stof(fields[9]);
                        if (!std::isfinite(*annotation.x_m) ||
                            !std::isfinite(*annotation.y_m) ||
                            !std::isfinite(*annotation.z_m) || *annotation.z_m <= 0.0F) {
                            throw std::invalid_argument("invalid 3D coordinates");
                        }
                    }
                } else if (fields[3] == "occluded") {
                    annotation.visible = false;
                } else {
                    throw std::invalid_argument("visibility must be visible or occluded");
                }
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid landmark annotation at line " +
                                         std::to_string(line_number));
            }
            annotations_[{annotation.filename, annotation.landmark}] = annotation;
        }
    }

    void save_annotations() const {
        if (!annotation_file_.parent_path().empty()) {
            std::filesystem::create_directories(annotation_file_.parent_path());
        }
        const auto temporary_path = annotation_file_.string() + ".tmp";
        std::ofstream output(temporary_path, std::ios::trunc);
        if (!output) {
            throw std::runtime_error("Cannot create landmark annotation file: " + temporary_path);
        }
        output << "frame_number,filename,landmark,visibility,x_px,y_px,depth_mm,x_m,y_m,z_m\n";
        output << std::fixed << std::setprecision(3);
        for (const auto& entry : annotations_) {
            const auto& annotation = entry.second;
            output << annotation.frame_number << ',' << driver4vr::csv_field(annotation.filename) << ','
                   << driver4vr::csv_field(annotation.landmark) << ','
                   << (annotation.visible ? "visible" : "occluded") << ',';
            if (annotation.visible) {
                output << annotation.x_px << ',' << annotation.y_px << ',';
                if (annotation.depth_mm) {
                    output << *annotation.depth_mm;
                }
                output << ',';
                if (annotation.x_m && annotation.y_m && annotation.z_m) {
                    output << *annotation.x_m << ',' << *annotation.y_m << ',' << *annotation.z_m;
                } else {
                    output << ",,";
                }
            } else {
                output << ",,,,,";
            }
            output << '\n';
        }
        output.flush();
        if (!output) {
            throw std::runtime_error("Failed while writing landmark annotations: " + temporary_path);
        }
        output.close();
        std::error_code error;
        std::filesystem::rename(temporary_path, annotation_file_, error);
        if (error) {
            std::filesystem::remove(annotation_file_, error);
            error.clear();
            std::filesystem::rename(temporary_path, annotation_file_, error);
            if (error) {
                throw std::runtime_error("Cannot publish landmark annotations: " + error.message());
            }
        }
    }

    void draw_annotation_overlay(cv::Mat& image) const {
        const auto filename = sequence_.current_path().filename().string();
        for (const auto& entry : annotations_) {
            const auto& annotation = entry.second;
            if (annotation.filename != filename || !annotation.visible) {
                continue;
            }
            const cv::Point point(
                static_cast<int>(std::lround(annotation.x_px)),
                static_cast<int>(std::lround(annotation.y_px)));
            cv::Scalar color(255, 255, 255);
            if (annotation.landmark.rfind("left_", 0U) == 0U) {
                color = cv::Scalar(255, 255, 0);
            } else if (annotation.landmark.rfind("right_", 0U) == 0U) {
                color = cv::Scalar(255, 0, 255);
            }
            const int radius = annotation.landmark == active_landmark_name() ? 7 : 4;
            cv::circle(image, point, radius, color, 2, cv::LINE_AA);
            cv::putText(image, annotation.landmark, point + cv::Point(8, -5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv::LINE_AA);
        }
        if (head_pose_mode_) {
            const auto pose = head_pose_annotations_.find(filename);
            std::ostringstream line;
            line << "HEAD POSE LABEL | ";
            if (pose != head_pose_annotations_.end()) {
                line << std::fixed << std::setprecision(1)
                     << "yaw " << pose->second.yaw_deg
                     << "  pitch " << pose->second.pitch_deg
                     << "  roll " << pose->second.roll_deg;
            } else {
                line << "not labelled";
            }
            line << " | selected "
                 << (active_pose_axis_ == 0 ? "YAW" :
                     active_pose_axis_ == 1 ? "PITCH" : "ROLL")
                 << " | [ ] = -/+ 5 deg";
            cv::putText(image, line.str(), cv::Point(10, 112),
                        cv::FONT_HERSHEY_SIMPLEX, 0.40,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }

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
        playing_ = !annotation_mode_;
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
                sequence_.directory(), options_.report_directory, intrinsics_,
                options_.onlykinect_trace, options_.robust_depth);
            std::ostringstream message;
            message << "Report saved: " << options_.report_directory.string()
                    << " (" << stats.frames << " frames)";
            status_message_ = message.str();
        } catch (const std::exception& error) {
            status_message_ = std::string("Report export failed: ") + error.what();
            std::cerr << status_message_ << '\n';
        }
    }

    std::optional<cv::Point> project_joint(
        const driver4vr::TrackedPoint& point,
        const cv::Size& image_size) const {
        if (point.state == driver4vr::TrackingState::Lost ||
            point.position_m.z <= 0.05F) {
            return std::nullopt;
        }
        const float u = intrinsics_.fx * point.position_m.x / point.position_m.z +
                        intrinsics_.cx;
        const float v = intrinsics_.fy * point.position_m.y / point.position_m.z +
                        intrinsics_.cy;
        if (!std::isfinite(u) || !std::isfinite(v) ||
            u < 0.0F || v < 0.0F ||
            u >= static_cast<float>(image_size.width) ||
            v >= static_cast<float>(image_size.height)) {
            return std::nullopt;
        }
        return cv::Point(static_cast<int>(std::lround(u)),
                         static_cast<int>(std::lround(v)));
    }

    void draw_upper_body_skeleton(cv::Mat& image) const {
        const auto& skeleton = tracking_output_.upper_body;
        if (!skeleton.valid) {
            return;
        }

        const cv::Scalar torso_color(180, 255, 180);
        const cv::Scalar left_color(255, 190, 40);
        const cv::Scalar right_color(40, 190, 255);

        const auto bone = [this, &image](
            const driver4vr::TrackedJoint& from,
            const driver4vr::TrackedJoint& to,
            const cv::Scalar& color) {
            const auto p0 = project_joint(from.point, image.size());
            const auto p1 = project_joint(to.point, image.size());
            if (p0 && p1) {
                const int thickness =
                    from.point.state == driver4vr::TrackingState::Observed &&
                    to.point.state == driver4vr::TrackingState::Observed ? 3 : 1;
                cv::line(image, *p0, *p1, color, thickness, cv::LINE_AA);
            }
        };
        const auto joint = [this, &image](
            const driver4vr::TrackedJoint& tracked,
            const char* label,
            const cv::Scalar& color) {
            const auto point = project_joint(tracked.point, image.size());
            if (!point) {
                return;
            }
            const bool observed =
                tracked.point.state == driver4vr::TrackingState::Observed;
            cv::circle(image, *point, observed ? 5 : 4, color,
                       observed ? cv::FILLED : 2, cv::LINE_AA);
            const std::string suffix = observed ? "" : "?";
            cv::putText(image, std::string(label) + suffix,
                        *point + cv::Point(7, -7),
                        cv::FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv::LINE_AA);
        };

        // Torso and neck chain.
        bone(skeleton.spine_base, skeleton.spine_mid, torso_color);
        bone(skeleton.spine_mid, skeleton.spine_shoulder, torso_color);
        bone(skeleton.spine_shoulder, skeleton.neck, torso_color);
        bone(skeleton.head, skeleton.neck, torso_color);

        // Leave palm markers to the final tracking result.
        bone(skeleton.spine_shoulder, skeleton.left_shoulder, left_color);
        bone(skeleton.left_shoulder, skeleton.left_elbow, left_color);
        bone(skeleton.left_elbow, skeleton.left_wrist, left_color);

        // Right arm.
        bone(skeleton.spine_shoulder, skeleton.right_shoulder, right_color);
        bone(skeleton.right_shoulder, skeleton.right_elbow, right_color);
        bone(skeleton.right_elbow, skeleton.right_wrist, right_color);

        joint(skeleton.spine_base, "SPINE", torso_color);
        joint(skeleton.spine_shoulder, "CHEST", torso_color);
        joint(skeleton.neck, "NECK", torso_color);
        joint(skeleton.left_shoulder, "L-SHOULDER", left_color);
        joint(skeleton.left_elbow, "L-ELBOW", left_color);
        joint(skeleton.left_wrist, "L-WRIST", left_color);
        joint(skeleton.right_shoulder, "R-SHOULDER", right_color);
        joint(skeleton.right_elbow, "R-ELBOW", right_color);
        joint(skeleton.right_wrist, "R-WRIST", right_color);
    }

    bool can_label_hands() const noexcept {
        return tracking_output_.hand_identity_available && !tracking_output_.hand_identity_ambiguous;
    }

    std::string hand_status() const {
        if (!tracking_output_.hand_identity_available) return "Hands: IDs unavailable";
        if (tracking_output_.hand_identity_ambiguous) return "Hands: IDs uncertain";
        return std::string("L: ") + driver4vr::to_string(tracking_output_.left_hand.state) +
               "  R: " + driver4vr::to_string(tracking_output_.right_hand.state);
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

        draw_upper_body_skeleton(image);
        if (show_raw_hands_ || !can_label_hands()) {
            const cv::Scalar raw(185, 185, 185);
            for (std::size_t i = 0; i < tracking_output_.hand_candidates.size(); ++i) {
                const auto& hand = tracking_output_.hand_candidates[i];
                const cv::Point center(static_cast<int>(std::lround(hand.center_x_px)),
                                       static_cast<int>(std::lround(hand.center_y_px)));
                cv::circle(image, center, 5, raw, 1, cv::LINE_AA);
                cv::putText(image, "RAW H" + std::to_string(i + 1U), center + cv::Point(8, 11),
                            cv::FONT_HERSHEY_SIMPLEX, 0.41, raw, 1, cv::LINE_AA);
            }
        }
        if (!can_label_hands()) return;

        const auto draw_hand = [&](const driver4vr::TrackedPoint& hand, const char* side,
                                   const cv::Scalar& color) {
            if (!driver4vr::valid_tracked_point(hand)) return;
            const auto center = project_joint(hand, image.size());
            if (!center) return;
            const bool observed = hand.state == driver4vr::TrackingState::Observed;
            const std::string label = std::string(side) + (observed ? " OBS" : " PRED");
            cv::circle(image, *center, 9, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::circle(image, *center, 9, color, 1, cv::LINE_AA);
            if (observed) cv::circle(image, *center, 4, color, cv::FILLED, cv::LINE_AA);

            const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, nullptr);
            const cv::Point text(
                std::clamp(center->x + 12, 0, std::max(0, image.cols - size.width - 3)),
                std::clamp(center->y - 10, std::min(size.height, image.rows - 1), image.rows - 1));
            cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::putText(image, label, text, cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
        };
        draw_hand(tracking_output_.left_hand, "L", cv::Scalar(255, 215, 65));
        draw_hand(tracking_output_.right_hand, "R", cv::Scalar(75, 135, 255));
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
        draw_annotation_overlay(color);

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
              << "   Upper skeleton: "
              << (tracking_output_.upper_body.valid ? "OnlyKinect" : "unavailable")
              << "   Joints: " << tracking_output_.upper_body.tracked_joints
              << " tracked / " << tracking_output_.upper_body.inferred_joints << " inferred"
              << "   CPU " << std::fixed << std::setprecision(1)
              << tracking_output_.onlykinect_average_frame_ms << " ms";
        cv::putText(color, line2.str(), cv::Point(10, 44),
                    cv::FONT_HERSHEY_SIMPLEX, 0.40,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        std::ostringstream line3;
        line3 << hand_status() << " | Body (mm): ";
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
            line4 << "   Sensor clock " << latest_metadata_->sensor_timestamp_ticks << " ticks"
                  << "   Source frame " << latest_metadata_->frame_index;
        }
        cv::putText(color, line4.str(), cv::Point(10, 88),
                    cv::FONT_HERSHEY_SIMPLEX, 0.40,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

        if (annotation_mode_) {
            std::ostringstream annotation_line;
            std::size_t visible_count = 0U;
            const auto current_filename = sequence_.current_path().filename().string();
            for (const auto& entry : annotations_) {
                if (entry.second.filename == current_filename && entry.second.visible) {
                    ++visible_count;
                }
            }
            annotation_line << "ANNOTATE ON | " << active_landmark_name()
                            << " | points this frame: " << visible_count
                            << " | click=visible I=occluded C=clear [ ]=joint TAB=side";
            cv::putText(color, annotation_line.str(), cv::Point(10, 134),
                        cv::FONT_HERSHEY_SIMPLEX, 0.34,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
        if (!status_message_.empty()) {
            cv::putText(color, status_message_, cv::Point(10, 156),
                        cv::FONT_HERSHEY_SIMPLEX, 0.36,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }

        cv::putText(color,
                    "O overlay | D raw hands | A annotate | H head | L left | T right | TAB side | E report | Q quit",
                    cv::Point(10, color.rows - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.31,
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
    bool show_raw_hands_{false};
    double speed_{1.0};
    std::string status_message_;
    std::filesystem::path annotation_file_;
    std::filesystem::path head_pose_file_;
    std::map<std::pair<std::string, std::string>, LandmarkAnnotation> annotations_;
    std::map<std::string, HeadPoseAnnotation> head_pose_annotations_;
    bool annotation_mode_{false};
    bool annotate_head_{true};
    bool head_pose_mode_{false};
    int active_pose_axis_{0};
    std::string active_hand_side_{"left"};
    std::size_t active_joint_index_{0U};
    bool redraw_requested_{false};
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
            "Usage: driver4vr_recording_viewer <recording-directory> [--min-mm N] [--max-mm N] [--fps N] [--report-dir PATH] [--landmarks PATH] [--onlykinect-trace] [--robust-depth]");
    }

    Options options;
    int first_option = 2;
    if (std::string(argv[1]) == "--export-report-only") {
        if (argc < 3) {
            throw std::invalid_argument(
                "Usage: driver4vr_recording_viewer --export-report-only <recording-directory> [--report-dir PATH] [--onlykinect-trace] [--robust-depth]");
        }
        options.export_report_only = true;
        options.recording_directory = argv[2];
        first_option = 3;
    } else {
        options.recording_directory = argv[1];
    }
    for (int i = first_option; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--robust-depth") {
            options.robust_depth = true;
            continue;
        }
        if (argument == "--onlykinect-trace") {
            options.onlykinect_trace = true;
            continue;
        }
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
        } else if (argument == "--landmarks") {
            options.annotation_file = value;
            if (options.annotation_file.empty()) {
                throw std::invalid_argument("--landmarks cannot be empty");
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
                sequence.directory(), options.report_directory, intrinsics,
                options.onlykinect_trace, options.robust_depth);
            return 0;
        }
        RecordingViewer viewer(options);
        return viewer.run();
    } catch (const std::exception& error) {
        std::cerr << "Recording viewer error: " << error.what() << '\n';
        return 1;
    }
}
