#pragma once

#include "driver4vr/depth_processing.hpp"

#include <cstdint>
#include <optional>

namespace driver4vr {

using TimestampNs = std::uint64_t;

enum class TrackId : std::uint8_t {
    Head,
    LeftHand,
    RightHand,
    Neck,
    LeftShoulder,
    RightShoulder,
    LeftElbow,
    RightElbow,
    SpineBase,
    SpineMid,
    SpineShoulder,
    LeftWrist,
    RightWrist,
    LeftHandTip,
    RightHandTip,
    LeftThumb,
    RightThumb
};

enum class TrackingState : std::uint8_t {
    Observed,
    Predicted,
    Lost
};

struct Quaternionf {
    float w{1.0F};
    float x{};
    float y{};
    float z{};
};

// Position is in Kinect optical camera-space metres (+X right, +Y down, +Z forward). Timestamp is monotonic nanoseconds.
// Lost points carry zero position confidence; their position is only the last
// bounded estimate and must not be interpreted as a current observation.
struct TrackedPoint {
    TrackId id{TrackId::Head};
    Point3f position_m{};
    float position_confidence{};
    TimestampNs timestamp_ns{};
    TrackingState state{TrackingState::Lost};
};

struct TrackedHead {
    TrackedPoint position{TrackId::Head};
    std::optional<Quaternionf> orientation{};
    float orientation_confidence{};
};

enum class JointSource : std::uint8_t {
    DepthGeometry,
    HandProposal,
    KinematicEstimate
};

struct TrackedJoint {
    TrackedPoint point{};
    JointSource source{JointSource::KinematicEstimate};
};

struct UpperBodySkeleton {
    bool valid{false};
    bool anatomical_sides_valid{false};
    int upstream_person_id{-1};
    int upstream_detected_people{};
    int upstream_segmented_people{};
    int upstream_skeleton_count{};
    float selected_person_iou{};
    int tracked_joints{};
    int inferred_joints{};
    float mean_confidence{};
    float yaw_degrees{};

    TrackedJoint head{TrackedPoint{TrackId::Head}};
    TrackedJoint spine_base{TrackedPoint{TrackId::SpineBase}};
    TrackedJoint spine_mid{TrackedPoint{TrackId::SpineMid}};
    TrackedJoint spine_shoulder{TrackedPoint{TrackId::SpineShoulder}};
    TrackedJoint neck{TrackedPoint{TrackId::Neck}};
    TrackedJoint left_shoulder{TrackedPoint{TrackId::LeftShoulder}};
    TrackedJoint left_elbow{TrackedPoint{TrackId::LeftElbow}};
    TrackedJoint left_wrist{TrackedPoint{TrackId::LeftWrist}};
    TrackedJoint left_hand{TrackedPoint{TrackId::LeftHand}};
    TrackedJoint left_hand_tip{TrackedPoint{TrackId::LeftHandTip}};
    TrackedJoint left_thumb{TrackedPoint{TrackId::LeftThumb}};
    TrackedJoint right_shoulder{TrackedPoint{TrackId::RightShoulder}};
    TrackedJoint right_elbow{TrackedPoint{TrackId::RightElbow}};
    TrackedJoint right_wrist{TrackedPoint{TrackId::RightWrist}};
    TrackedJoint right_hand{TrackedPoint{TrackId::RightHand}};
    TrackedJoint right_hand_tip{TrackedPoint{TrackId::RightHandTip}};
    TrackedJoint right_thumb{TrackedPoint{TrackId::RightThumb}};
};

[[nodiscard]] bool valid_tracked_point(const TrackedPoint& point) noexcept;
// Select the freshest usable observation while preferring observed over predicted.
// The preferred source wins ties; a lost/invalid preferred point never erases a usable fallback.
[[nodiscard]] TrackedPoint prefer_tracked_point(
    const TrackedPoint& fallback, const TrackedPoint& preferred) noexcept;
[[nodiscard]] bool valid_tracked_head(const TrackedHead& head) noexcept;
[[nodiscard]] const char* to_string(TrackId id) noexcept;
[[nodiscard]] const char* to_string(TrackingState state) noexcept;

} // namespace driver4vr
