#pragma once
#include "driver4vr/depth_frame.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>
namespace driver4vr {
struct Point3f { float x{}; float y{}; float z{}; };
struct CameraIntrinsics {
    float fx{594.214f}; float fy{591.041f};
    float cx{339.308f}; float cy{242.739f};
};
struct Component2D {
    std::size_t area{}, min_x{}, min_y{}, max_x{}, max_y{};
    float center_x{}, center_y{}, median_depth_mm{};
    Point3f center_3d_m{};
    std::vector<std::size_t> pixel_indices;
};
struct SegmentationConfig {
    std::uint16_t min_depth_mm{350};
    std::uint16_t max_depth_mm{5000};
    std::size_t min_area{12};
    std::size_t max_area{100000};
    // Prevent gradual room/floor depth gradients from chaining into one component.
    std::uint16_t max_component_depth_span_mm{650};
};
[[nodiscard]] std::vector<Component2D> find_depth_components(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics = {},
    const SegmentationConfig& config = {});
} // namespace driver4vr
