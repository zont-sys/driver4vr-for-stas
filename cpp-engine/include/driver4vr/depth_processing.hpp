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
    float physical_width_mm{};
    float physical_height_mm{};
    float physical_depth_mm{};
    float min_height_above_floor_mm{};
    float max_height_above_floor_mm{};
    bool floor_geometry_valid{false};
    bool touches_left{false};
    bool touches_right{false};
    std::vector<std::size_t> pixel_indices;
};

struct DepthPlane {
    Point3f normal{};
    float offset_mm{};
};

struct DepthSceneModel {
    std::vector<DepthPlane> planes; // floor first, then up to two vertical room planes
    Point3f up_normal{};
    bool floor_valid{false};
    std::size_t frames_since_update{1000};
    std::size_t frame_width{};
    std::size_t frame_height{};
    CameraIntrinsics intrinsics{};
    bool intrinsics_valid{false};
};
struct SegmentationConfig {
    std::uint16_t min_depth_mm{350};
    std::uint16_t max_depth_mm{5000};
    std::size_t min_area{12};
    std::size_t max_area{100000};
    // Prevent gradual room/floor depth gradients from chaining into one component.
    std::uint16_t max_component_depth_span_mm{650}; // fallback for small synthetic / non-Kinect frames
    bool robust_3d_sampling{false}; // recover isolated bad seeds without changing raw depth
};
[[nodiscard]] std::vector<Component2D> find_depth_components(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics = {},
    const SegmentationConfig& config = {},
    DepthSceneModel* scene_model = nullptr);
} // namespace driver4vr
