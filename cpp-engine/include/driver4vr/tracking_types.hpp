#pragma once

#include "driver4vr/depth_processing.hpp"

#include <cstdint>
#include <optional>

namespace driver4vr {

using TimestampNs = std::uint64_t;

enum class TrackId : std::uint8_t {
    Head,
    LeftHand,
    RightHand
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

[[nodiscard]] bool valid_tracked_point(const TrackedPoint& point) noexcept;
[[nodiscard]] bool valid_tracked_head(const TrackedHead& head) noexcept;
[[nodiscard]] const char* to_string(TrackId id) noexcept;
[[nodiscard]] const char* to_string(TrackingState state) noexcept;

} // namespace driver4vr
