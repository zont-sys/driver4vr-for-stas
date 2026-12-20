#include "driver4vr/depth_tracking_pipeline.hpp"

#include <utility>

namespace driver4vr {

DepthTrackingPipeline::DepthTrackingPipeline(DepthTrackingConfig config)
    : detection_config_(config.detection),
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
}

DepthTrackingFrame DepthTrackingPipeline::process(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    TimestampNs timestamp_ns) {
    const auto candidates = detector_.detect(frame, intrinsics);

    DepthTrackingFrame result;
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
    result.hand_candidates = candidates.hands;

    if (candidates.head) {
        result.head.position = head_filter_.update(
            candidates.head->position_m, candidates.head->confidence, timestamp_ns);
    } else {
        result.head.position = head_filter_.miss(timestamp_ns);
    }
    // Orientation is deliberately absent until a separate head-pose estimator
    // has been validated on real labelled Kinect recordings.
    result.head.orientation.reset();
    result.head.orientation_confidence = 0.0F;

    const auto hands = hand_tracker_.update(candidates.hands, timestamp_ns);
    result.left_hand = hands.left_hand;
    result.right_hand = hands.right_hand;
    result.hand_identity_ambiguous = hands.identity_ambiguous;
    return result;
}

void DepthTrackingPipeline::reset() noexcept {
    detector_ = DepthAnchorDetector{detection_config_};
    head_filter_.reset();
    hand_tracker_.reset();
}

} // namespace driver4vr
