#pragma once

#include "driver4vr/depth_anchor_detector.hpp"
#include "driver4vr/hand_identity_tracker.hpp"
#include "driver4vr/tracking_types.hpp"

#include <vector>

namespace driver4vr {

struct DepthTrackingConfig {
    DepthAnchorConfig detection{};
    TemporalFilterConfig head_temporal{};
    HandIdentityConfig hand_identity{};
};

struct DepthTrackingFrame {
    TrackedHead head{};
    TrackedPoint left_hand{TrackId::LeftHand};
    TrackedPoint right_hand{TrackId::RightHand};
    bool body_found{false};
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

private:
    DepthAnchorConfig detection_config_;
    DepthAnchorDetector detector_;
    TemporalPointTracker head_filter_;
    HandIdentityTracker hand_tracker_;
};

} // namespace driver4vr
