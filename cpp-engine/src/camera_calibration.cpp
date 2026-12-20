#include "driver4vr/camera_calibration.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>

namespace driver4vr {
namespace {

constexpr const char* calibration_magic = "DRIVER4VR_KINECT_INTRINSICS_V1";

void validate(const CameraIntrinsics& intrinsics) {
    if (!valid_camera_intrinsics(intrinsics)) {
        throw std::invalid_argument(
            "Camera intrinsics must be finite, have positive focal lengths, and place the principal point inside the image");
    }
}

} // namespace

bool valid_camera_intrinsics(const CameraIntrinsics& intrinsics) noexcept {
    constexpr float image_width = 640.0F;
    constexpr float image_height = 480.0F;
    return std::isfinite(intrinsics.fx) && std::isfinite(intrinsics.fy) &&
           std::isfinite(intrinsics.cx) && std::isfinite(intrinsics.cy) &&
           intrinsics.fx > 0.0F && intrinsics.fy > 0.0F &&
           intrinsics.cx >= 0.0F && intrinsics.cx < image_width &&
           intrinsics.cy >= 0.0F && intrinsics.cy < image_height;
}

CameraIntrinsics load_camera_intrinsics(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("Cannot open camera calibration: " + path.string());
    }

    std::string magic;
    CameraIntrinsics intrinsics{};
    if (!(input >> magic) || magic != calibration_magic ||
        !(input >> intrinsics.fx >> intrinsics.fy >> intrinsics.cx >> intrinsics.cy)) {
        throw std::runtime_error("Invalid or unsupported camera calibration file: " + path.string());
    }

    std::string trailing;
    if (input >> trailing) {
        throw std::runtime_error("Unexpected extra data in camera calibration file: " + path.string());
    }

    validate(intrinsics);
    return intrinsics;
}

void save_camera_intrinsics(const std::filesystem::path& path, const CameraIntrinsics& intrinsics) {
    validate(intrinsics);

    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        throw std::runtime_error("Cannot write camera calibration: " + path.string());
    }

    output << calibration_magic << '\n'
           << std::setprecision(std::numeric_limits<float>::max_digits10)
           << intrinsics.fx << ' ' << intrinsics.fy << ' '
           << intrinsics.cx << ' ' << intrinsics.cy << '\n';
    output.flush();
    if (!output) {
        throw std::runtime_error("Failed while writing camera calibration: " + path.string());
    }
}

} // namespace driver4vr
