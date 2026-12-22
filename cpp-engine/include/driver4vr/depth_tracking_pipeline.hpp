#pragma once

#include <optional>

#include "driver4vr/depth_anchor_detector.hpp"
#include "driver4vr/hand_identity_tracker.hpp"
#include "driver4vr/onlykinect_skeleton_adapter.hpp"
#include "driver4vr/tracking_types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace driver4vr {

struct DepthTrackingConfig {
    DepthAnchorConfig detection{};
    TemporalFilterConfig head_temporal{};
    // OnlyKinect already performs per-joint temporal estimation; avoid double filtering.
    HandIdentityConfig hand_identity{};
};

struct DepthTrackingFrame {
    TrackedHead head{};
    TrackedPoint left_hand{TrackId::LeftHand};
    TrackedPoint right_hand{TrackId::RightHand};
    UpperBodySkeleton upper_body{};
    bool hand_identity_available{false};
    int onlykinect_quality_level{};
    float onlykinect_average_frame_ms{};
    float depth_anchor_detector_ms{};
    float onlykinect_input_conversion_ms{};
    float onlykinect_detector_ms{};
    float onlykinect_estimator_ms{};
    float onlykinect_total_ms{};
    float pipeline_total_ms{};
    bool body_found{false};
    std::size_t body_area{};
    bool body_size_valid{false};
    bool body_bounds_valid{false};
    std::size_t body_min_x_px{};
    std::size_t body_min_y_px{};
    std::size_t body_max_x_px{};
    std::size_t body_max_y_px{};
    float body_width_mm{};
    float body_height_mm{};
    float body_depth_mm{};
    bool floor_geometry_valid{false};
    std::size_t scene_plane_count{};
    bool head_profile_used{false};
    int head_profile_stage{};
    bool hand_identity_ambiguous{false};
    std::vector<AnchorCandidate> hand_candidates;
};

// Connects per-frame depth proposals to the three semantic anchor tracks.
// Geometry requires explicit hand calibration. The skeleton can also identify
// anatomical hands when both arm chains are available.
class DepthTrackingPipeline {
public:
    explicit DepthTrackingPipeline(DepthTrackingConfig config = {});

    void calibrate_hands(
        Point3f anatomical_left_m,
        Point3f anatomical_right_m,
        TimestampNs timestamp_ns,
        float confidence = 1.0F);

    [[nodiscard]] DepthTrackingFrame process(
        const DepthFrame& frame,
        const CameraIntrinsics& intrinsics,
        TimestampNs timestamp_ns);

    void reset() noexcept;
    [[nodiscard]] bool set_onlykinect_trace_enabled(bool enabled) noexcept;
    [[nodiscard]] std::string take_onlykinect_trace();
    [[nodiscard]] bool hand_identity_calibrated() const noexcept {
        return hand_tracker_.calibrated();
    }

private:
    DepthAnchorConfig detection_config_;
    float hand_association_distance_m_;
    float hand_ambiguity_margin_m_;
    DepthAnchorDetector detector_;
    TemporalPointTracker head_filter_;
    HandIdentityTracker hand_tracker_;
    OnlyKinectSkeletonAdapter onlykinect_skeleton_;
    std::optional<TimestampNs> latest_timestamp_ns_;
};

} // namespace driver4vr
