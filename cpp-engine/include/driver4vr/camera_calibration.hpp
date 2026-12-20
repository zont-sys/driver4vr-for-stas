#pragma once

#include "driver4vr/depth_processing.hpp"

#include <filesystem>

namespace driver4vr {

// Persisted pinhole intrinsics for a 640x480 Kinect v1 depth image.
// Coordinates use +X right, +Y down, +Z forward; distances are in metres.
[[nodiscard]] CameraIntrinsics load_camera_intrinsics(const std::filesystem::path& path);
void save_camera_intrinsics(const std::filesystem::path& path, const CameraIntrinsics& intrinsics);
[[nodiscard]] bool valid_camera_intrinsics(const CameraIntrinsics& intrinsics) noexcept;

} // namespace driver4vr
