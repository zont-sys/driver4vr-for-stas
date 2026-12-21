#pragma once

#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"
#include "driver4vr/tracking_types.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace driver4vr {

struct OnlyKinectTimingBreakdown {
    float input_conversion_ms{};
    float detector_ms{};
    float estimator_ms{};
    float total_ms{};
};

// CPU-only adapter around the depth segmentation and 3D skeleton estimator
// vendored from OnlyKinect. The PImpl keeps upstream global types out of the
// public Driver4VR headers.
class OnlyKinectSkeletonAdapter {
public:
    OnlyKinectSkeletonAdapter();
    ~OnlyKinectSkeletonAdapter();

    OnlyKinectSkeletonAdapter(const OnlyKinectSkeletonAdapter&) = delete;
    OnlyKinectSkeletonAdapter& operator=(const OnlyKinectSkeletonAdapter&) = delete;
    OnlyKinectSkeletonAdapter(OnlyKinectSkeletonAdapter&&) noexcept;
    OnlyKinectSkeletonAdapter& operator=(OnlyKinectSkeletonAdapter&&) noexcept;

    [[nodiscard]] UpperBodySkeleton update(
        const DepthFrame& frame,
        const CameraIntrinsics& intrinsics,
        TimestampNs timestamp_ns,
        bool selected_bounds_valid,
        std::size_t selected_min_x,
        std::size_t selected_min_y,
        std::size_t selected_max_x,
        std::size_t selected_max_y);

    void reset() noexcept;
    [[nodiscard]] float average_frame_ms() const noexcept;
    [[nodiscard]] int quality_level() const noexcept;
    [[nodiscard]] OnlyKinectTimingBreakdown timings() const noexcept;
    [[nodiscard]] bool set_trace_enabled(bool enabled) noexcept;
    [[nodiscard]] std::string take_trace();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace driver4vr
