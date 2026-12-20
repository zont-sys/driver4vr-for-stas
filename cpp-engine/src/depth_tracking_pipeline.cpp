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
