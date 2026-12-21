#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/depth_anchor_detector.hpp"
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

        driver4vr::DepthAnchorDetector detector;
        std::size_t frame_index = 0;
        while (const auto frame = sequence.next()) {
            const auto anchors = detector.detect(*frame, intrinsics);
            std::cout << std::fixed << std::setprecision(3)
                      << "frame=" << frame_index
                      << " file=" << sequence.current_path().filename().string()
                      << " size=" << frame->width << "x" << frame->height;
            if (sequence.current_metadata()) {
                std::cout << " arrival_ns=" << sequence.current_metadata()->arrival_monotonic_ns
                          << " sensor_ticks=" << sequence.current_metadata()->sensor_timestamp_ticks;
            }
            std::cout << " body=" << (anchors.body_found ? "yes" : "no")
                      << " body_area=" << anchors.body_area
                      << " scene_planes=" << anchors.scene_plane_count
                      << " floor_geometry=" << (anchors.floor_geometry_valid ? "yes" : "no")
                      << " head_profile=" << (anchors.head_profile_used ? "yes" : "fallback")
                      << " head_profile_stage=" << anchors.head_profile_stage
                      << " head_profile_cap_mm=(" << anchors.head_profile_cap_width_mm
                      << ',' << anchors.head_profile_cap_height_mm << ')'
                      << " head_profile_bands=(" << anchors.head_profile_neck_band
                      << ',' << anchors.head_profile_shoulders_band << ')'
                      << " head_profile_pixels=" << anchors.head_profile_pixels;
            if (anchors.floor_geometry_valid) {
                std::cout << " body_size_m=("
                          << anchors.body_width_mm / 1000.0F << ','
                          << anchors.body_height_mm / 1000.0F << ','
                          << anchors.body_depth_mm / 1000.0F << ')';
            }

            if (anchors.head) {
                std::cout << " head_px=(" << anchors.head->center_x_px << ','
                          << anchors.head->center_y_px << ") head_xyz_m=("
                          << anchors.head->position_m.x << ',' << anchors.head->position_m.y
                          << ',' << anchors.head->position_m.z << ") head_conf="
                          << anchors.head->confidence;
            } else {
                std::cout << " head=lost";
            }

            std::cout << " hand_candidates=" << anchors.hands.size();
            for (std::size_t i = 0; i < anchors.hands.size(); ++i) {
                const auto& hand = anchors.hands[i];
                std::cout << " hand" << i << "_px=(" << hand.center_x_px << ','
                          << hand.center_y_px << ") hand" << i << "_xyz_m=("
                          << hand.position_m.x << ',' << hand.position_m.y << ','
                          << hand.position_m.z << ") hand" << i << "_conf="
                          << hand.confidence;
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
