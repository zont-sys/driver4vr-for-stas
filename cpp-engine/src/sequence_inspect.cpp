#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/depth_processing.hpp"
#include "driver4vr/pgm_sequence.hpp"

#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: driver4vr_depth_sequence_inspect <recording-directory> [--loop]\n";
        return 2;
    }

    const bool loop = argc == 3 && std::string(argv[2]) == "--loop";
    if (argc == 3 && !loop) {
        std::cerr << "Unknown option: " << argv[2] << '\n';
        return 2;
    }

    try {
        driver4vr::PgmSequenceSource sequence(argv[1], loop);
        const auto calibration_path = sequence.directory() / "camera_intrinsics.txt";
        driver4vr::CameraIntrinsics intrinsics{};
        if (std::filesystem::exists(calibration_path)) {
            intrinsics = driver4vr::load_camera_intrinsics(calibration_path);
            std::cout << "Calibration: recorded Kinect factory intrinsics\n";
        } else {
            std::cerr << "Warning: no camera_intrinsics.txt; using provisional intrinsics.\n";
        }
        std::cout << "Frames: " << sequence.frame_count()
                  << " (lexicographical filename order)\n";

        std::size_t frame_index = 0;
        while (const auto frame = sequence.next()) {
            const auto components = driver4vr::find_depth_components(*frame, intrinsics);
            std::cout << std::fixed << std::setprecision(3)
                      << "frame=" << frame_index
                      << " file=" << sequence.current_path().filename().string()
                      << " size=" << frame->width << "x" << frame->height
                      << " components=" << components.size();

            if (!components.empty()) {
                const auto& largest = components.front();
                std::cout << " largest_area=" << largest.area
                          << " center_px=(" << largest.center_x << ',' << largest.center_y << ')'
                          << " xyz_m=(" << largest.center_3d_m.x << ','
                          << largest.center_3d_m.y << ',' << largest.center_3d_m.z << ')';
            }
            std::cout << '\n';
            ++frame_index;
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Depth sequence inspection failed: " << error.what() << '\n';
        return 1;
    }
}
