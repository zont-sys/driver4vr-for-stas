#pragma once

#include "driver4vr/depth_anchor_detector.hpp"
#include "driver4vr/hand_identity_tracker.hpp"
#include "driver4vr/tracking_types.hpp"

#include <cstddef>
#include <vector>

namespace driver4vr {

struct DepthTrackingConfig {
    DepthAnchorConfig detection{};
    TemporalFilterConfig head_temporal{};
    TemporalFilterConfig upper_body_temporal{};
    HandIdentityConfig hand_identity{};
};

struct DepthTrackingFrame {
    TrackedHead head{};
    TrackedPoint left_hand{TrackId::LeftHand};
    TrackedPoint right_hand{TrackId::RightHand};
    UpperBodySkeleton upper_body{};
    bool hand_identity_calibrated{false};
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
// Hand identity must be calibrated explicitly before hand outputs become valid.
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
    [[nodiscard]] bool hand_identity_calibrated() const noexcept {
        return hand_tracker_.calibrated();
    }

private:
    DepthAnchorConfig detection_config_;
    DepthAnchorDetector detector_;
    TemporalPointTracker head_filter_;
    TemporalPointTracker left_shoulder_filter_;
    TemporalPointTracker right_shoulder_filter_;
    TemporalPointTracker neck_filter_;
    HandIdentityTracker hand_tracker_;
};

} // namespace driver4vr
