#include "driver4vr/tracking_types.hpp"

#include <cmath>

namespace driver4vr {
namespace {

bool valid_confidence(float value) noexcept {
    return std::isfinite(value) && value >= 0.0F && value <= 1.0F;
}

bool valid_position(const Point3f& value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool valid_orientation(const Quaternionf& value) noexcept {
    if (!std::isfinite(value.w) || !std::isfinite(value.x) ||
        !std::isfinite(value.y) || !std::isfinite(value.z)) {
        return false;
    }
    const double norm_squared =
        static_cast<double>(value.w) * value.w +
        static_cast<double>(value.x) * value.x +
        static_cast<double>(value.y) * value.y +
        static_cast<double>(value.z) * value.z;
    return norm_squared > 0.5 && norm_squared < 1.5;
}

} // namespace

bool valid_tracked_point(const TrackedPoint& point) noexcept {
    const bool valid_id =
        point.id == TrackId::Head || point.id == TrackId::LeftHand ||
        point.id == TrackId::RightHand || point.id == TrackId::Neck ||
        point.id == TrackId::LeftShoulder || point.id == TrackId::RightShoulder ||
        point.id == TrackId::LeftElbow || point.id == TrackId::RightElbow ||
        point.id == TrackId::SpineBase || point.id == TrackId::SpineMid ||
        point.id == TrackId::SpineShoulder || point.id == TrackId::LeftWrist ||
        point.id == TrackId::RightWrist || point.id == TrackId::LeftHandTip ||
        point.id == TrackId::RightHandTip || point.id == TrackId::LeftThumb ||
        point.id == TrackId::RightThumb;
    const bool valid_state = point.state == TrackingState::Observed ||
                             point.state == TrackingState::Predicted ||
                             point.state == TrackingState::Lost;
    if (!valid_id || !valid_state || !valid_position(point.position_m) ||
        !valid_confidence(point.position_confidence)) {
        return false;
    }
    if (point.state == TrackingState::Lost) {
        return point.position_confidence == 0.0F;
    }
    return point.position_confidence > 0.0F;
}

TrackedPoint prefer_tracked_point(
    const TrackedPoint& fallback, const TrackedPoint& preferred) noexcept {
    if (fallback.id != preferred.id) {
        return fallback;
    }

    const bool fallback_usable =
        valid_tracked_point(fallback) && fallback.state != TrackingState::Lost;
    const bool preferred_usable =
        valid_tracked_point(preferred) && preferred.state != TrackingState::Lost;

    if (!preferred_usable) {
        return fallback;
    }
    if (!fallback_usable) {
        return preferred;
    }

    if (fallback.state != preferred.state) {
        return preferred.state == TrackingState::Observed ? preferred : fallback;
    }
    if (fallback.timestamp_ns != preferred.timestamp_ns) {
        return preferred.timestamp_ns > fallback.timestamp_ns ? preferred : fallback;
    }
    return preferred.position_confidence >= fallback.position_confidence
        ? preferred
        : fallback;
}

bool valid_tracked_head(const TrackedHead& head) noexcept {
    if (head.position.id != TrackId::Head ||
        !valid_tracked_point(head.position) ||
        !valid_confidence(head.orientation_confidence)) {
        return false;
    }

    if (!head.orientation) {
        return head.orientation_confidence == 0.0F;
    }
    return valid_orientation(*head.orientation) && head.orientation_confidence > 0.0F;
}

const char* to_string(TrackId id) noexcept {
    switch (id) {
    case TrackId::Head: return "head";
    case TrackId::LeftHand: return "left_hand";
    case TrackId::RightHand: return "right_hand";
    case TrackId::Neck: return "neck";
    case TrackId::LeftShoulder: return "left_shoulder";
    case TrackId::RightShoulder: return "right_shoulder";
    case TrackId::LeftElbow: return "left_elbow";
    case TrackId::RightElbow: return "right_elbow";
    case TrackId::SpineBase: return "spine_base";
    case TrackId::SpineMid: return "spine_mid";
    case TrackId::SpineShoulder: return "spine_shoulder";
    case TrackId::LeftWrist: return "left_wrist";
    case TrackId::RightWrist: return "right_wrist";
    case TrackId::LeftHandTip: return "left_hand_tip";
    case TrackId::RightHandTip: return "right_hand_tip";
    case TrackId::LeftThumb: return "left_thumb";
    case TrackId::RightThumb: return "right_thumb";
    }
    return "unknown";
}

const char* to_string(TrackingState state) noexcept {
    switch (state) {
    case TrackingState::Observed: return "observed";
    case TrackingState::Predicted: return "predicted";
    case TrackingState::Lost: return "lost";
    }
    return "unknown";
}

} // namespace driver4vr
