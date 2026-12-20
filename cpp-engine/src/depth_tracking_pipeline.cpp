#include "driver4vr/depth_tracking_pipeline.hpp"

#include <algorithm>
#include <utility>

namespace driver4vr {
namespace {

Point3f midpoint(Point3f left, Point3f right) noexcept {
    return {
        (left.x + right.x) * 0.5F,
        (left.y + right.y) * 0.5F,
        (left.z + right.z) * 0.5F
    };
}

TrackedPoint interpolate_track(
    TrackId id,
    const TrackedPoint& from,
    const TrackedPoint& to,
    float amount,
    float confidence_scale,
    TimestampNs timestamp_ns) noexcept {
    const Point3f position{
        from.position_m.x + (to.position_m.x - from.position_m.x) * amount,
        from.position_m.y + (to.position_m.y - from.position_m.y) * amount,
        from.position_m.z + (to.position_m.z - from.position_m.z) * amount
    };

    if (from.state == TrackingState::Lost || to.state == TrackingState::Lost) {
        return TrackedPoint{id, position, 0.0F, timestamp_ns, TrackingState::Lost};
    }

    const TrackingState state =
        from.state == TrackingState::Observed && to.state == TrackingState::Observed
            ? TrackingState::Observed
            : TrackingState::Predicted;
    const float confidence = std::clamp(
        std::min(from.position_confidence, to.position_confidence) * confidence_scale,
        0.0F, 1.0F);
    if (confidence <= 0.0F) {
        return TrackedPoint{id, position, 0.0F, timestamp_ns, TrackingState::Lost};
    }
    return TrackedPoint{id, position, confidence, timestamp_ns, state};
}

} // namespace

DepthTrackingPipeline::DepthTrackingPipeline(DepthTrackingConfig config)
    : detection_config_(config.detection),
      detector_(detection_config_),
      head_filter_(TrackId::Head, config.head_temporal),
      left_shoulder_filter_(TrackId::LeftShoulder, config.upper_body_temporal),
      right_shoulder_filter_(TrackId::RightShoulder, config.upper_body_temporal),
      neck_filter_(TrackId::Neck, config.upper_body_temporal),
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
    result.hand_identity_calibrated = hand_tracker_.calibrated();

    auto& skeleton = result.upper_body;
    skeleton.anatomical_sides_calibrated = result.hand_identity_calibrated;
    skeleton.left_hand = TrackedJoint{result.left_hand, JointSource::HandProposal};
    skeleton.right_hand = TrackedJoint{result.right_hand, JointSource::HandProposal};

    if (result.hand_identity_calibrated &&
        candidates.shoulder_camera_left && candidates.shoulder_camera_right) {
        const auto& left_shoulder_candidate =
            hand_tracker_.anatomical_left_is_camera_left()
                ? *candidates.shoulder_camera_left
                : *candidates.shoulder_camera_right;
        const auto& right_shoulder_candidate =
            hand_tracker_.anatomical_left_is_camera_left()
                ? *candidates.shoulder_camera_right
                : *candidates.shoulder_camera_left;

        skeleton.left_shoulder.point = left_shoulder_filter_.update(
            left_shoulder_candidate.position_m,
            left_shoulder_candidate.confidence, timestamp_ns);
        skeleton.right_shoulder.point = right_shoulder_filter_.update(
            right_shoulder_candidate.position_m,
            right_shoulder_candidate.confidence, timestamp_ns);
    } else {
        skeleton.left_shoulder.point = left_shoulder_filter_.miss(timestamp_ns);
        skeleton.right_shoulder.point = right_shoulder_filter_.miss(timestamp_ns);
    }

    const auto shoulder_midpoint = midpoint(
        skeleton.left_shoulder.point.position_m,
        skeleton.right_shoulder.point.position_m);
    const auto neck_target = interpolate_track(
        TrackId::Neck,
        result.head.position,
        TrackedPoint{
            TrackId::Neck,
            Point3f{shoulder_midpoint.x, shoulder_midpoint.y, shoulder_midpoint.z},
            std::min(skeleton.left_shoulder.point.position_confidence,
                     skeleton.right_shoulder.point.position_confidence),
            timestamp_ns,
            skeleton.left_shoulder.point.state == TrackingState::Observed &&
                    skeleton.right_shoulder.point.state == TrackingState::Observed
                ? TrackingState::Observed
                : TrackingState::Predicted
        },
        0.72F, 0.58F, timestamp_ns);
    if (neck_target.state == TrackingState::Lost) {
        skeleton.neck.point = neck_filter_.miss(timestamp_ns);
    } else {
        skeleton.neck.point = neck_filter_.update(
            neck_target.position_m, neck_target.position_confidence, timestamp_ns);
    }
    skeleton.neck.source = JointSource::KinematicEstimate;

    skeleton.left_elbow.point = interpolate_track(
        TrackId::LeftElbow,
        skeleton.left_shoulder.point,
        skeleton.left_hand.point,
        0.52F, 0.62F, timestamp_ns);
    skeleton.right_elbow.point = interpolate_track(
        TrackId::RightElbow,
        skeleton.right_shoulder.point,
        skeleton.right_hand.point,
        0.52F, 0.62F, timestamp_ns);
    skeleton.left_elbow.source = JointSource::KinematicEstimate;
    skeleton.right_elbow.source = JointSource::KinematicEstimate;
    skeleton.left_shoulder.source = JointSource::DepthGeometry;
    skeleton.right_shoulder.source = JointSource::DepthGeometry;

    return result;
}

void DepthTrackingPipeline::reset() noexcept {
    detector_ = DepthAnchorDetector{detection_config_};
    head_filter_.reset();
    left_shoulder_filter_.reset();
    right_shoulder_filter_.reset();
    neck_filter_.reset();
    hand_tracker_.reset();
}

} // namespace driver4vr
