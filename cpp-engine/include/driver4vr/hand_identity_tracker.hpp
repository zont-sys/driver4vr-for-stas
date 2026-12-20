#pragma once

#include "driver4vr/depth_anchor_detector.hpp"
#include "driver4vr/temporal_filter.hpp"

#include <array>
#include <vector>

namespace driver4vr {

struct HandIdentityConfig {
    TemporalFilterConfig temporal{};
    float max_association_distance_m{0.45F};
    float ambiguity_margin_m{0.04F};
    float max_association_speed_mps{6.0F};
};

struct HandTrackingResult {
    TrackedPoint left_hand{TrackId::LeftHand};
    TrackedPoint right_hand{TrackId::RightHand};
    bool identity_ambiguous{false};
};

// Maintains anatomical IDs for an unordered pair of hand candidates.
// Call calibrate() with explicitly identified anatomical left/right positions
// while the user holds a distinct calibration pose. Image halves are never used.
class HandIdentityTracker {
public:
    explicit HandIdentityTracker(HandIdentityConfig config = {});

    void calibrate(
        Point3f anatomical_left_m,
        Point3f anatomical_right_m,
        TimestampNs timestamp_ns,
        float confidence = 1.0F);

    [[nodiscard]] HandTrackingResult update(
        const std::vector<AnchorCandidate>& unordered_candidates,
        TimestampNs timestamp_ns);

    void reset() noexcept;
    [[nodiscard]] bool calibrated() const noexcept { return calibrated_; }
    // Camera X is negative on the image-left side. The sign is captured from
    // the user's explicit anatomical LEFT/RIGHT calibration, never inferred
    // from a single frame.
    [[nodiscard]] bool anatomical_left_is_camera_left() const noexcept {
        return calibrated_ && anatomical_left_camera_left_;
    }

private:
    struct TrackMemory {
        Point3f last_observed_position{};
        Point3f velocity_mps{};
        TimestampNs last_observed_timestamp_ns{};
        bool has_observation{false};
    };

    [[nodiscard]] Point3f predict(const TrackMemory& track, TimestampNs timestamp_ns) const;
    [[nodiscard]] bool active(const TrackMemory& track, TimestampNs timestamp_ns) const noexcept;
    [[nodiscard]] HandTrackingResult miss_both(TimestampNs timestamp_ns, bool ambiguous);
    void record_observation(
        TrackMemory& track, Point3f position_m, TimestampNs timestamp_ns);

    HandIdentityConfig config_;
    TemporalPointTracker left_filter_;
    TemporalPointTracker right_filter_;
    std::array<TrackMemory, 2> memory_{};
    bool calibrated_{false};
    bool anatomical_left_camera_left_{true};
    bool has_timestamp_{false};
    TimestampNs last_timestamp_ns_{0};
};

} // namespace driver4vr
