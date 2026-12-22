#include "driver4vr/depth_tracking_pipeline.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace driver4vr {

namespace {

bool observed_hand(const TrackedPoint& hand, TrackId id) noexcept {
    return hand.id == id && hand.state == TrackingState::Observed && valid_tracked_point(hand);
}

double separation(Point3f a, Point3f b) noexcept {
    return std::hypot(static_cast<double>(a.x) - b.x,
                      static_cast<double>(a.y) - b.y,
                      static_cast<double>(a.z) - b.z);
}

} // namespace

DepthTrackingPipeline::DepthTrackingPipeline(DepthTrackingConfig config)
    : detection_config_(config.detection),
      hand_association_distance_m_(config.hand_identity.max_association_distance_m),
      hand_ambiguity_margin_m_(config.hand_identity.ambiguity_margin_m),
      detector_(detection_config_),
      head_filter_(TrackId::Head, config.head_temporal),
      hand_tracker_(config.hand_identity) {}

void DepthTrackingPipeline::calibrate_hands(
    Point3f anatomical_left_m,
    Point3f anatomical_right_m,
    TimestampNs timestamp_ns,
    float confidence) {
    hand_tracker_.calibrate(
        anatomical_left_m, anatomical_right_m, timestamp_ns, confidence);
    if (!latest_timestamp_ns_ || timestamp_ns > *latest_timestamp_ns_) {
        latest_timestamp_ns_ = timestamp_ns;
    }
}

DepthTrackingFrame DepthTrackingPipeline::process(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    TimestampNs timestamp_ns) {
    if (latest_timestamp_ns_ && timestamp_ns <= *latest_timestamp_ns_) {
        throw std::invalid_argument("Depth tracking timestamps must be strictly increasing");
    }
    const auto pipeline_start = std::chrono::steady_clock::now();
    const auto detector_start = std::chrono::steady_clock::now();
    auto candidates = detector_.detect(frame, intrinsics);
    const float anchor_detector_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - detector_start).count();

    DepthTrackingFrame result;
    result.depth_anchor_detector_ms = anchor_detector_ms;
    result.body_found = candidates.body_found;
    result.body_area = candidates.body_area;
    result.body_size_valid = candidates.floor_geometry_valid;
    result.body_bounds_valid = candidates.body_bounds_valid;
    result.body_min_x_px = candidates.body_min_x_px;
    result.body_min_y_px = candidates.body_min_y_px;
    result.body_max_x_px = candidates.body_max_x_px;
    result.body_max_y_px = candidates.body_max_y_px;
    result.body_width_mm = candidates.body_width_mm;
    result.body_height_mm = candidates.body_height_mm;
    result.body_depth_mm = candidates.body_depth_mm;
    result.floor_geometry_valid = candidates.floor_geometry_valid;
    result.scene_plane_count = candidates.scene_plane_count;
    result.head_profile_used = candidates.head_profile_used;
    result.head_profile_stage = candidates.head_profile_stage;

    // Keep the original geometric anchors alive as a conservative fallback.
    // The full upper-body pose is supplied by the vendored OnlyKinect estimator.
    if (candidates.head) {
        result.head.position = head_filter_.update(
            candidates.head->position_m, candidates.head->confidence, timestamp_ns);
    } else {
        result.head.position = head_filter_.miss(timestamp_ns);
    }
    result.head.orientation.reset();
    result.head.orientation_confidence = 0.0F;

    const auto fallback_hands = hand_tracker_.update(candidates.hands, timestamp_ns);
    result.hand_candidates = std::move(candidates.hands);
    result.left_hand = fallback_hands.left_hand;
    result.right_hand = fallback_hands.right_hand;
    result.hand_identity_ambiguous = fallback_hands.identity_ambiguous;
    result.hand_identity_available = hand_tracker_.calibrated();

    result.upper_body = onlykinect_skeleton_.update(
        frame, intrinsics, timestamp_ns,
        candidates.body_bounds_valid,
        candidates.body_min_x_px, candidates.body_min_y_px,
        candidates.body_max_x_px, candidates.body_max_y_px);
    result.onlykinect_quality_level = onlykinect_skeleton_.quality_level();
    result.onlykinect_average_frame_ms = onlykinect_skeleton_.average_frame_ms();
    const auto onlykinect_timing = onlykinect_skeleton_.timings();
    result.onlykinect_input_conversion_ms = onlykinect_timing.input_conversion_ms;
    result.onlykinect_detector_ms = onlykinect_timing.detector_ms;
    result.onlykinect_estimator_ms = onlykinect_timing.estimator_ms;
    result.onlykinect_total_ms = onlykinect_timing.total_ms;

    if (result.upper_body.valid) {
        // Keep a current depth observation ahead of an inferred/predicted
        // skeleton head, and preserve the geometric fallback across skeleton gaps.
        result.head.position = prefer_tracked_point(
            result.head.position, result.upper_body.head.point);
    }

    // OnlyKinect performs body-facing estimation, limb-side continuity and
    // temporal side correction from the segmented person. Prefer its
    // anatomical hand tracks when both shoulder/elbow chains are available.
    if (result.upper_body.anatomical_sides_valid) {
        result.left_hand = prefer_tracked_point(
            result.left_hand, result.upper_body.left_hand.point);
        result.right_hand = prefer_tracked_point(
            result.right_hand, result.upper_body.right_hand.point);

        // Valid shoulder/elbow chains establish anatomical orientation, but
        // they do not prove that both hand tracks are currently usable.
        const bool both_hands_usable =
            valid_tracked_point(result.left_hand) &&
            valid_tracked_point(result.right_hand) &&
            result.left_hand.id == TrackId::LeftHand &&
            result.right_hand.id == TrackId::RightHand &&
            result.left_hand.state != TrackingState::Lost &&
            result.right_hand.state != TrackingState::Lost;
        if (both_hands_usable) {
            result.hand_identity_available = true;
            const auto& skeleton_left = result.upper_body.left_hand.point;
            const auto& skeleton_right = result.upper_body.right_hand.point;
            const auto supports_opposite = [this](const TrackedPoint& geometry,
                                                   const TrackedPoint& same_side,
                                                   const TrackedPoint& other_side) {
                if (!observed_hand(geometry, same_side.id)) {
                    return false;
                }
                const auto opposite_distance =
                    separation(geometry.position_m, other_side.position_m);
                return opposite_distance <= hand_association_distance_m_ &&
                       opposite_distance + hand_ambiguity_margin_m_ <
                           separation(geometry.position_m, same_side.position_m);
            };
            // Compare only fresh observations. Predicted joints can sustain the
            // existing overlay but cannot establish a conflict between sources.
            result.hand_identity_ambiguous =
                observed_hand(skeleton_left, TrackId::LeftHand) &&
                observed_hand(skeleton_right, TrackId::RightHand) &&
                (supports_opposite(fallback_hands.left_hand, skeleton_left, skeleton_right) ||
                 supports_opposite(fallback_hands.right_hand, skeleton_right, skeleton_left));
            if (result.hand_identity_ambiguous) {
                // The sources disagree on anatomical identity. Retain only a
                // bounded prediction; do not expose disputed measurements.
                const auto prediction_or_lost = [timestamp_ns](const TrackedPoint& fallback) {
                    if (fallback.state == TrackingState::Predicted && valid_tracked_point(fallback)) {
                        return fallback;
                    }
                    return TrackedPoint{fallback.id, {}, 0.0F, timestamp_ns, TrackingState::Lost};
                };
                result.left_hand = prediction_or_lost(fallback_hands.left_hand);
                result.right_hand = prediction_or_lost(fallback_hands.right_hand);
            }
        }
    }

    result.pipeline_total_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - pipeline_start).count();
    latest_timestamp_ns_ = timestamp_ns;
    return result;
}

bool DepthTrackingPipeline::set_onlykinect_trace_enabled(bool enabled) noexcept {
    return onlykinect_skeleton_.set_trace_enabled(enabled);
}

std::string DepthTrackingPipeline::take_onlykinect_trace() {
    return onlykinect_skeleton_.take_trace();
}

void DepthTrackingPipeline::reset() noexcept {
    detector_ = DepthAnchorDetector{detection_config_};
    head_filter_.reset();
    hand_tracker_.reset();
    onlykinect_skeleton_.reset();
    latest_timestamp_ns_.reset();
}

} // namespace driver4vr
