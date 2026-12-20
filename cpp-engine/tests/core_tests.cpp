#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + message);
    }
}
}

int main() {
    using namespace driver4vr;

    try {
        DepthFrame frame{32, 24, std::vector<std::uint16_t>(32 * 24, 0)};
        for (std::size_t y = 3; y < 9; ++y) {
            for (std::size_t x = 4; x < 10; ++x) {
                frame.depth_mm[y * 32 + x] = 1500;
            }
        }
        for (std::size_t y = 14; y < 20; ++y) {
            for (std::size_t x = 22; x < 28; ++x) {
                frame.depth_mm[y * 32 + x] = 1800;
            }
        }

        const auto blobs = find_depth_components(frame, CameraIntrinsics{100, 100, 16, 12});
        require(blobs.size() == 2, "two disconnected depth regions should be detected");

        const auto first = std::find_if(blobs.begin(), blobs.end(),
            [](const Component2D& blob) { return blob.median_depth_mm == 1500.0F; });
        const auto second = std::find_if(blobs.begin(), blobs.end(),
            [](const Component2D& blob) { return blob.median_depth_mm == 1800.0F; });
        require(first != blobs.end() && second != blobs.end(), "both depth regions should retain their median depth");
        require(first->area == 36 && second->area == 36, "component areas should be exact");
        require(std::abs(first->center_x - 6.5F) < 1e-5F, "first component X centroid");
        require(std::abs(first->center_y - 5.5F) < 1e-5F, "first component Y centroid");
        require(std::abs(first->center_3d_m.z - 1.5F) < 1e-5F, "back-projected Z coordinate");
        require(std::abs(first->center_3d_m.x - (-0.1425F)) < 1e-4F, "back-projected X coordinate");
        require(std::abs(first->center_3d_m.y - 0.0975F) < 1e-4F, "back-projected Y coordinate");

        SegmentationConfig area_filter;
        area_filter.min_area = 37;
        area_filter.max_area = 100;
        require(find_depth_components(frame, CameraIntrinsics{}, area_filter).empty(),
                "minimum-area filter should reject 36-pixel regions");

        DepthFrame edge_frame{4, 2, {1000, 1000, 1600, 1600, 0, 0, 0, 0}};
        SegmentationConfig edge_config;
        edge_config.min_area = 1;
        edge_config.max_area = 16;
        const auto edge_blobs = find_depth_components(edge_frame, CameraIntrinsics{}, edge_config);
        require(edge_blobs.size() == 2, "a depth discontinuity above the edge threshold should split components");

        bool rejected_bad_frame = false;
        try {
            DepthFrame bad{2, 2, {1, 2, 3}};
            (void)find_depth_components(bad);
        } catch (const std::invalid_argument&) {
            rejected_bad_frame = true;
        }
        require(rejected_bad_frame, "mismatched frame storage should be rejected");

        bool rejected_bad_config = false;
        try {
            SegmentationConfig bad;
            bad.max_depth_mm = bad.min_depth_mm;
            (void)find_depth_components(frame, CameraIntrinsics{}, bad);
        } catch (const std::invalid_argument&) {
            rejected_bad_config = true;
        }
        require(rejected_bad_config, "invalid segmentation configuration should be rejected");

        std::cout << "core tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
