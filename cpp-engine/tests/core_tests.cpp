#include "driver4vr/camera_calibration.hpp"
#include "driver4vr/csv_row.hpp"
#include "driver4vr/depth_anchor_detector.hpp"
#include "driver4vr/depth_tracking_pipeline.hpp"
#include "driver4vr/hand_identity_tracker.hpp"
#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"
#include "driver4vr/pgm_sequence.hpp"
#include "driver4vr/temporal_filter.hpp"
#include "driver4vr/tracking_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void write_pgm(const std::filesystem::path& path, std::size_t width, std::size_t height,
               const std::vector<std::uint16_t>& pixels) {
    if (pixels.size() != width * height) {
        throw std::runtime_error("Invalid test PGM pixel count");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Could not create test PGM");
    }
    output << "P5\n" << width << ' ' << height << "\n10000\n";
    for (const auto pixel : pixels) {
        output.put(static_cast<char>((pixel >> 8U) & 0xffU));
        output.put(static_cast<char>(pixel & 0xffU));
    }
    if (!output) {
        throw std::runtime_error("Could not write test PGM");
    }
}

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
        require(std::abs(first->center_3d_m.y - (-0.0975F)) < 1e-4F, "back-projected Y coordinate follows Kinect optical +Y-down convention");

        // Full-resolution synthetic floor exercises the 3D scene-model path.
        const CameraIntrinsics floor_intrinsics{};
        DepthFrame floor_frame{
            640, 480, std::vector<std::uint16_t>(640U * 480U, 0)
        };
        for (std::size_t y = 205; y < floor_frame.height; ++y) {
            const float normalized_y =
                (static_cast<float>(y) - floor_intrinsics.cy) / floor_intrinsics.fy;
            const float denominator = 0.95F * normalized_y + 0.312F;
            if (denominator <= 0.0F) {
                continue;
            }
            const auto depth = static_cast<std::uint16_t>(
                std::lround(1140.0F / denominator));
            if (depth < 350U || depth > 4500U) {
                continue;
            }
            for (std::size_t x = 0; x < floor_frame.width; ++x) {
                floor_frame.depth_mm[y * floor_frame.width + x] = depth;
            }
        }

        DepthSceneModel scene_model;
        (void)find_depth_components(floor_frame, floor_intrinsics, {}, &scene_model);
        require(scene_model.floor_valid && scene_model.intrinsics_valid,
                "full-resolution floor should initialize a cached 3D scene model");
        (void)find_depth_components(floor_frame, floor_intrinsics, {}, &scene_model);
        require(scene_model.frames_since_update == 2,
                "unchanged intrinsics should reuse the cached room planes");

        DepthAnchorDetector empty_floor_detector;
        const auto floor_without_person = empty_floor_detector.detect(floor_frame, floor_intrinsics);
        require(!floor_without_person.body_found && floor_without_person.scene_plane_count > 0,
                "room geometry diagnostics must survive frames without a person");

        CameraIntrinsics changed_intrinsics = floor_intrinsics;
        changed_intrinsics.fy *= 1.05F;
        (void)find_depth_components(floor_frame, changed_intrinsics, {}, &scene_model);
        require(scene_model.floor_valid &&
                std::abs(scene_model.intrinsics.fy - changed_intrinsics.fy) < 1e-3F &&
                scene_model.frames_since_update == 1,
                "changing camera intrinsics must rebuild the cached 3D room model");

        DepthFrame sparse_frame{
            640, 480, std::vector<std::uint16_t>(640U * 480U, 0)
        };
        for (int i = 0; i < 9; ++i) {
            (void)find_depth_components(sparse_frame, changed_intrinsics, {}, &scene_model);
        }
        require(scene_model.frames_since_update == 9,
                "sparse-depth fallback frames should count toward scene-model refresh");
        (void)find_depth_components(floor_frame, changed_intrinsics, {}, &scene_model);
        require(scene_model.floor_valid && scene_model.frames_since_update == 1,
                "the first dense frame after prolonged sparse depth should refresh room planes");

        // Synthetic connected human silhouette: head, torso, arms, and legs.
        DepthFrame person{160, 120, std::vector<std::uint16_t>(160 * 120, 0)};
        const auto fill_rect = [&person](int x0, int y0, int x1, int y1, std::uint16_t depth) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    person.depth_mm[static_cast<std::size_t>(y) * person.width +
                                    static_cast<std::size_t>(x)] = depth;
                }
            }
        };
        fill_rect(72, 12, 88, 30, 1800);
        fill_rect(68, 28, 92, 82, 1800);
        fill_rect(26, 40, 72, 47, 1800);
        fill_rect(88, 40, 134, 47, 1800);
        fill_rect(70, 80, 78, 115, 1800);
        fill_rect(82, 80, 90, 115, 1800);

        DepthAnchorConfig anchor_config;
        anchor_config.segmentation.min_area = 20;
        anchor_config.min_body_area = 500;
        anchor_config.min_head_pixels = 20;
        anchor_config.min_hand_pixels = 8;
        DepthAnchorDetector anchor_detector(anchor_config);
        const CameraIntrinsics person_intrinsics{120.0F, 120.0F, 80.0F, 60.0F};
        const auto anchors = anchor_detector.detect(person, person_intrinsics);
        require(anchors.body_found, "connected human silhouette should be found");
        require(anchors.body_bounds_valid &&
                anchors.body_min_x_px <= anchors.body_max_x_px &&
                anchors.body_min_y_px <= anchors.body_max_y_px,
                "selected person should expose a valid image-space bounding box");
        require(anchors.head.has_value(), "head should be proposed from the body-relative top cap");
        require(anchors.head->center_y_px < 40.0F, "head proposal should be in the upper silhouette");
        require(anchors.hands.size() == 2, "two spatially distinct hand proposals should be returned");
        require(std::abs(anchors.hands[0].center_x_px - anchors.hands[1].center_x_px) > 50.0F,
                "hand proposals should remain unordered but spatially distinct");

        // Both hands are above the head. The full upper silhouette remains searchable.
        DepthFrame raised_person{160, 120, std::vector<std::uint16_t>(160 * 120, 0)};
        const auto fill_raised = [&raised_person](int x0, int y0, int x1, int y1) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    raised_person.depth_mm[static_cast<std::size_t>(y) * raised_person.width +
                                           static_cast<std::size_t>(x)] = 1800;
                }
            }
        };
        fill_raised(72, 20, 88, 38);
        fill_raised(68, 37, 92, 82);
        fill_raised(58, 2, 65, 50);
        fill_raised(95, 2, 102, 50);
        fill_raised(70, 80, 78, 115);
        fill_raised(82, 80, 90, 115);
        const auto raised_anchors = anchor_detector.detect(raised_person, person_intrinsics);
        require(raised_anchors.head.has_value(), "head should remain detectable with both arms raised");
        require(raised_anchors.head->center_y_px >= 25.0F &&
                raised_anchors.head->center_y_px <= 35.0F,
                "raised arms must not pull the head estimate above the actual head component");
        require(raised_anchors.hands.size() == 2, "raised arms should produce two hand proposals");
        require(raised_anchors.hands[0].center_y_px < raised_anchors.head->center_y_px + 5.0F ||
                raised_anchors.hands[1].center_y_px < raised_anchors.head->center_y_px + 5.0F,
                "raised-hand proposals must not be restricted to below-head image rows");

        // Detached raised arms at a slightly different depth must still be part
        // of the human silhouette; head location must remain tied to the torso.
        DepthFrame detached_raised{160, 120, std::vector<std::uint16_t>(160 * 120, 0)};
        const auto fill_detached = [&detached_raised](int x0, int y0, int x1, int y1,
                                                       std::uint16_t depth) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    detached_raised.depth_mm[static_cast<std::size_t>(y) * detached_raised.width +
                                             static_cast<std::size_t>(x)] = depth;
                }
            }
        };
        fill_detached(72, 20, 88, 38, 1800);
        fill_detached(68, 37, 92, 82, 1800);
        fill_detached(58, 2, 65, 50, 2000);
        fill_detached(95, 2, 102, 50, 2000);
        fill_detached(70, 80, 78, 115, 1800);
        fill_detached(82, 80, 90, 115, 1800);
        const auto detached_anchors = anchor_detector.detect(detached_raised, person_intrinsics);
        require(detached_anchors.head.has_value(),
                "head should be found when both raised arms form separate depth components");
        require(detached_anchors.head->center_y_px >= 25.0F &&
                detached_anchors.head->center_y_px <= 35.0F,
                "detached raised arms must not shift the head centre");
        require(detached_anchors.hands.size() == 2,
                "detached raised arm components should still yield two hand proposals");

        // A smooth room-depth gradient must not chain across the whole
        // image and outvote a smaller, isolated person silhouette.
        DepthFrame gradient_background{160, 120, std::vector<std::uint16_t>(160 * 120)};
        for (std::size_t y = 0; y < gradient_background.height; ++y) {
            for (std::size_t x = 0; x < gradient_background.width; ++x) {
                gradient_background.depth_mm[y * gradient_background.width + x] =
                    static_cast<std::uint16_t>(2600 + x * 5);
            }
        }
        const auto fill_gradient_person = [&gradient_background](
            int x0, int y0, int x1, int y1, std::uint16_t depth) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    gradient_background.depth_mm[
                        static_cast<std::size_t>(y) * gradient_background.width +
                        static_cast<std::size_t>(x)] = depth;
                }
            }
        };
        fill_gradient_person(72, 12, 88, 30, 1800);
        fill_gradient_person(68, 28, 92, 82, 1800);
        fill_gradient_person(26, 40, 72, 47, 1800);
        fill_gradient_person(88, 40, 134, 47, 1800);
        fill_gradient_person(70, 80, 78, 115, 1800);
        fill_gradient_person(82, 80, 90, 115, 1800);
        const auto gradient_anchors = anchor_detector.detect(
            gradient_background, person_intrinsics);
        require(gradient_anchors.body_found,
                "person must remain detectable in front of a smooth depth-gradient background");
        require(gradient_anchors.head.has_value(),
                "depth-gradient background must not replace the head proposal");
        require(gradient_anchors.head->center_y_px < 40.0F,
                "head proposal must stay on the person rather than the background");

        // A larger unrelated component must not steal the selected person
        // while the previous person remains visible in the next frame.
        DepthFrame two_people_first{320, 240, std::vector<std::uint16_t>(320 * 240, 0)};
        const auto fill_two_people = [](DepthFrame& target, int x0, int y0,
                                        int x1, int y1, std::uint16_t depth) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    target.depth_mm[static_cast<std::size_t>(y) * target.width +
                                    static_cast<std::size_t>(x)] = depth;
                }
            }
        };
        fill_two_people(two_people_first, 20, 30, 89, 170, 1800);
        fill_two_people(two_people_first, 180, 60, 230, 160, 1800);
        DepthAnchorDetector multi_person_detector(anchor_config);
        const auto initial_person = multi_person_detector.detect(
            two_people_first, CameraIntrinsics{240.0F, 240.0F, 160.0F, 120.0F});
        require(initial_person.body_found && initial_person.body_min_x_px < 100,
                "initial geometric selection should choose the larger left component");

        DepthFrame two_people_second{320, 240, std::vector<std::uint16_t>(320 * 240, 0)};
        fill_two_people(two_people_second, 20, 30, 89, 170, 1800);
        fill_two_people(two_people_second, 160, 20, 249, 189, 1800);
        const auto stable_person = multi_person_detector.detect(
            two_people_second, CameraIntrinsics{240.0F, 240.0F, 160.0F, 120.0F});
        require(stable_person.body_found && stable_person.body_min_x_px < 100 &&
                stable_person.body_max_x_px < 100,
                "person selection should remain on the previous spatial track when another component grows");

        DepthFrame only_right_person{320, 240, std::vector<std::uint16_t>(320 * 240, 0)};
        fill_two_people(only_right_person, 160, 20, 249, 189, 1800);
        const auto changed_scene = multi_person_detector.detect(
            only_right_person, CameraIntrinsics{240.0F, 240.0F, 160.0F, 120.0F});
        require(changed_scene.body_found && changed_scene.body_min_x_px >= 100,
                "temporal continuity must not hard-lock the detector when only a new component remains");

        // Full-size Kinect-like scene: a sloped floor and a large wall must
        // be removed before the 3D person cluster is selected. The person is
        // intentionally clipped by the bottom image edge and raises both arms.
        DepthFrame room_scene{640, 480, std::vector<std::uint16_t>(640 * 480, 0)};
        const CameraIntrinsics room_intrinsics{575.815735F, 575.815735F, 320.0F, 240.0F};
        const Point3f floor_normal{0.02F, -0.995F, -0.10F};
        const auto fill_scene_pixel = [&room_scene](int x, int y, std::uint16_t depth) {
            if (x >= 0 && y >= 0 && x < 640 && y < 480) {
                room_scene.depth_mm[static_cast<std::size_t>(y) * room_scene.width +
                                    static_cast<std::size_t>(x)] = depth;
            }
        };
        for (int y = 0; y < 480; ++y) {
            for (int x = 0; x < 640; ++x) {
                const float ray_x = (static_cast<float>(x) - room_intrinsics.cx) /
                                    room_intrinsics.fx;
                const float ray_y = (static_cast<float>(y) - room_intrinsics.cy) /
                                    room_intrinsics.fy;
                const float denominator = floor_normal.x * ray_x +
                                           floor_normal.y * ray_y + floor_normal.z;
                if (denominator < -0.1F) {
                    const float floor_depth = -1500.0F / denominator;
                    if (floor_depth >= 350.0F && floor_depth <= 4500.0F) {
                        fill_scene_pixel(x, y, static_cast<std::uint16_t>(floor_depth));
                    }
                }
            }
        }
        // A close, broad but physically short planar object is deliberately
        // made more dominant than the distant wall. It must be rejected as a
        // wall without preventing RANSAC from finding the real room wall.
        for (int y = 0; y <= 160; ++y) {
            for (int x = 0; x < 640; ++x) {
                fill_scene_pixel(x, y, 3500);
            }
        }
        for (int y = 70; y <= 369; ++y) {
            for (int x = 95; x <= 544; ++x) {
                fill_scene_pixel(x, y, 1400);
            }
        }
        const auto distance_to_segment = [](float px, float py, float ax, float ay,
                                             float bx, float by) {
            const float dx = bx - ax;
            const float dy = by - ay;
            const float length_squared = dx * dx + dy * dy;
            const float t = length_squared > 1e-6F
                ? std::clamp(((px - ax) * dx + (py - ay) * dy) / length_squared,
                             0.0F, 1.0F)
                : 0.0F;
            return std::hypot(px - (ax + t * dx), py - (ay + t * dy));
        };
        for (int y = 8; y <= 470; ++y) {
            for (int x = 225; x <= 415; ++x) {
                const bool head_pixel =
                    ((x - 320) * (x - 320)) / 720.0F +
                    ((y - 62) * (y - 62)) / 900.0F <= 1.0F;
                const bool neck_pixel = x >= 306 && x <= 334 && y >= 90 && y <= 136;
                const bool torso_pixel = x >= 280 && x <= 360 && y >= 130 && y <= 315;
                const bool left_arm = distance_to_segment(
                    static_cast<float>(x), static_cast<float>(y), 286.0F, 145.0F,
                    246.0F, 22.0F) <= 15.0F;
                const bool right_arm = distance_to_segment(
                    static_cast<float>(x), static_cast<float>(y), 354.0F, 145.0F,
                    394.0F, 22.0F) <= 15.0F;
                const bool left_hand =
                    ((x - 246) * (x - 246) + (y - 20) * (y - 20)) <= 180;
                const bool right_hand =
                    ((x - 394) * (x - 394) + (y - 20) * (y - 20)) <= 180;
                const bool legs =
                    (x >= 280 && x <= 315 && y >= 290) ||
                    (x >= 325 && x <= 360 && y >= 290);
                if (!(head_pixel || neck_pixel || torso_pixel || left_arm || right_arm ||
                      left_hand || right_hand || legs)) {
                    continue;
                }
                const float curved_depth =
                    1800.0F + 65.0F * std::sin(static_cast<float>(x) * 0.055F) +
                    45.0F * std::sin(static_cast<float>(y) * 0.035F);
                fill_scene_pixel(x, y, static_cast<std::uint16_t>(curved_depth));
            }
        }
        DepthSceneModel room_model;
        (void)find_depth_components(room_scene, room_intrinsics, {}, &room_model);
        require(room_model.floor_valid && room_model.planes.size() >= 2,
                "rejecting a dominant non-wall plane must not stop the search for the real wall");
        const auto wall_alignment =
            room_model.planes.size() >= 2
                ? std::abs(room_model.planes[1].normal.x * room_model.up_normal.x +
                           room_model.planes[1].normal.y * room_model.up_normal.y +
                           room_model.planes[1].normal.z * room_model.up_normal.z)
                : 1.0F;
        require(wall_alignment < 0.25F,
                "accepted room wall normal should remain perpendicular to the floor normal");

        DepthAnchorDetector scene_detector(anchor_config);
        const auto scene_anchors = scene_detector.detect(room_scene, room_intrinsics);
        require(scene_anchors.body_found,
                "3D floor/wall removal should leave a human-sized foreground cluster");
        require(scene_anchors.head.has_value(),
                "3D scene segmentation should retain the head with both arms raised");
        require(scene_anchors.head_profile_stage > 0,
                "3D head profile diagnostics should run when floor geometry is valid");
        require(scene_anchors.body_area > 5000,
                "the selected 3D person cluster should contain more than a small background fragment");

        constexpr std::size_t hand_seed = 22U * 640U + 246U;
        constexpr std::size_t good_neighbour = hand_seed - 1U;
        auto robust_config = anchor_config;
        robust_config.segmentation.robust_3d_sampling = true;
        const auto leftmost_hand = [](const DepthAnchorCandidates& anchors) -> const AnchorCandidate& {
            return *std::min_element(anchors.hands.begin(), anchors.hands.end(),
                [](const AnchorCandidate& a, const AnchorCandidate& b) {
                    return a.position_m.x < b.position_m.x;
                });
        };
        DepthAnchorDetector robust_clean_detector(robust_config);
        const auto robust_clean = robust_clean_detector.detect(room_scene, room_intrinsics);
        require(scene_anchors.hands.size() == 2U && robust_clean.hands.size() == 2U &&
                robust_clean.body_area == scene_anchors.body_area &&
                leftmost_hand(robust_clean).support_pixels == leftmost_hand(scene_anchors).support_pixels,
                "robust 3D sampling must preserve a clean room and hand silhouette");

        for (const std::uint16_t outlier_depth : {std::uint16_t{0}, std::uint16_t{1200}}) {
            auto noisy_room = room_scene;
            noisy_room.depth_mm[hand_seed] = outlier_depth;
            const auto original = noisy_room.depth_mm;
            DepthAnchorDetector ordinary(anchor_config);
            DepthAnchorDetector robust(robust_config);
            const auto ordinary_result = ordinary.detect(noisy_room, room_intrinsics);
            const auto robust_result = robust.detect(noisy_room, room_intrinsics);
            require(ordinary_result.hands.size() == 2U && robust_result.hands.size() == 2U &&
                    robust_result.body_area == ordinary_result.body_area + 15U &&
                    leftmost_hand(robust_result).support_pixels >
                        leftmost_hand(ordinary_result).support_pixels &&
                    noisy_room.depth_mm == original,
                    "an isolated seed error must not drop 15 measured neighbours from the silhouette");
            DepthSceneModel repaired;
            const auto components = find_depth_components(
                noisy_room, room_intrinsics, robust_config.segmentation, &repaired);
            const auto has_neighbor_without_bad_seed = std::any_of(
                components.begin(), components.end(), [&](const Component2D& component) {
                    if (component.area < 5000U) return false;
                    const auto& pixels = component.pixel_indices;
                    return std::find(pixels.begin(), pixels.end(), good_neighbour) != pixels.end() &&
                           std::find(pixels.begin(), pixels.end(), hand_seed) == pixels.end();
                });
            require(repaired.floor_valid && has_neighbor_without_bad_seed,
                    "use the measured neighbour without inserting the bad sample");
        }

        auto narrow_edge = room_scene;
        narrow_edge.depth_mm[hand_seed] = 1680;
        narrow_edge.depth_mm[hand_seed + 1U] = 1680;
        DepthAnchorDetector ordinary_edge(anchor_config);
        DepthAnchorDetector robust_edge(robust_config);
        const auto edge_before = ordinary_edge.detect(narrow_edge, room_intrinsics);
        const auto edge_after = robust_edge.detect(narrow_edge, room_intrinsics);
        require(edge_before.hands.size() == 2U && edge_after.hands.size() == 2U &&
                edge_before.body_area == edge_after.body_area &&
                leftmost_hand(edge_before).support_pixels == leftmost_hand(edge_after).support_pixels,
                "a seed with a same-depth neighbour represents an edge, not an isolated error");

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

        bool rejected_too_many_hand_candidates = false;
        try {
            DepthAnchorConfig invalid_anchor_config = anchor_config;
            invalid_anchor_config.max_hand_candidates = 3;
            DepthAnchorDetector invalid_detector(invalid_anchor_config);
        } catch (const std::invalid_argument&) {
            rejected_too_many_hand_candidates = true;
        }
        require(rejected_too_many_hand_candidates,
                "detector must not emit more hand candidates than the identity tracker accepts");

        bool rejected_bad_anchor_fraction = false;
        try {
            DepthAnchorConfig invalid_anchor_config = anchor_config;
            invalid_anchor_config.head_top_fraction = 1.0F;
            DepthAnchorDetector invalid_detector(invalid_anchor_config);
        } catch (const std::invalid_argument&) {
            rejected_bad_anchor_fraction = true;
        }
        require(rejected_bad_anchor_fraction,
                "detector must reject invalid body-relative ROI fractions");

        const auto sequence_dir =
            std::filesystem::temp_directory_path() / "driver4vr_pgm_sequence_tests";
        std::filesystem::remove_all(sequence_dir);
        std::filesystem::create_directories(sequence_dir);
        write_pgm(sequence_dir / "depth_000002.pgm", 2, 2, {2000, 2001, 2002, 2003});
        write_pgm(sequence_dir / "depth_000001.pgm", 2, 2, {1000, 1001, 1002, 1003});
        {
            std::ofstream metadata(sequence_dir / "recording.csv");
            metadata << "filename,frame_index,sensor_timestamp_ticks,arrival_monotonic_ns\n"
                     << "depth_000001.pgm,17,2002155,123456789\n"
                     << "depth_000002.pgm,18,4004310,156789123\n";
        }

        const CameraIntrinsics saved_intrinsics{580.25F, 579.5F, 320.0F, 240.0F};
        const auto calibration_path = sequence_dir / "camera_intrinsics.txt";
        save_camera_intrinsics(calibration_path, saved_intrinsics);
        const auto loaded_intrinsics = load_camera_intrinsics(calibration_path);
        require(std::abs(loaded_intrinsics.fx - saved_intrinsics.fx) < 1e-5F &&
                std::abs(loaded_intrinsics.fy - saved_intrinsics.fy) < 1e-5F &&
                std::abs(loaded_intrinsics.cx - saved_intrinsics.cx) < 1e-5F &&
                std::abs(loaded_intrinsics.cy - saved_intrinsics.cy) < 1e-5F,
                "saved Kinect intrinsics should round-trip without losing precision");

        bool rejected_non_finite_intrinsics = false;
        try {
            CameraIntrinsics invalid = saved_intrinsics;
            invalid.fx = std::numeric_limits<float>::quiet_NaN();
            save_camera_intrinsics(sequence_dir / "invalid_intrinsics.txt", invalid);
        } catch (const std::invalid_argument&) {
            rejected_non_finite_intrinsics = true;
        }
        require(rejected_non_finite_intrinsics, "non-finite intrinsics should be rejected");

        {
            std::ofstream ignored(sequence_dir / "notes.txt");
            ignored << "not a depth frame";
        }

        PgmSequenceSource sequence(sequence_dir);
        require(sequence.frame_count() == 2, "sequence source should ignore non-PGM files");
        const auto sequence_frame_1 = sequence.next();
        require(sequence_frame_1.has_value(), "first sequence frame should be available");
        require(sequence_frame_1->at(0, 0) == 1000, "sequence should sort zero-padded filenames");
        require(sequence.current_path().filename() == "depth_000001.pgm",
                "sequence should expose the current source filename");
        require(sequence.current_metadata().has_value() &&
                sequence.current_metadata()->frame_index == 17 &&
                sequence.current_metadata()->sensor_timestamp_ticks == 2002155U &&
                sequence.current_metadata()->arrival_monotonic_ns == 123456789ULL,
                "sequence should restore sensor and monotonic timestamps from recording.csv");
        const auto sequence_frame_2 = sequence.next();
        require(sequence_frame_2.has_value() && sequence_frame_2->at(0, 0) == 2000,
                "second sequence frame should be decoded as 16-bit millimetres");
        require(!sequence.next().has_value(), "non-looping sequence should stop at EOF");
        require(sequence.frames_read() == 2, "sequence frame count should reflect delivered frames");
        require(sequence.current_metadata().has_value() &&
                sequence.current_metadata()->arrival_monotonic_ns == 156789123ULL,
                "second recorded frame should carry its own capture timestamp");

        sequence.rewind();
        require(sequence.frames_read() == 0 && sequence.current_path().empty() &&
                !sequence.current_metadata().has_value(),
                "rewind should reset playback position and metadata");
        require(sequence.next().has_value(), "rewound sequence should replay from the first frame");

        PgmSequenceSource looping_sequence(sequence_dir, true);
        require(looping_sequence.next().has_value(), "looping sequence first frame");
        require(looping_sequence.next().has_value(), "looping sequence second frame");
        const auto looped_frame = looping_sequence.next();
        require(looped_frame.has_value() && looped_frame->at(0, 0) == 1000,
                "looping sequence should restart deterministically at EOF");

        const auto metadata_sequence_dir = sequence_dir / "metadata_validation";
        std::filesystem::create_directories(metadata_sequence_dir);
        write_pgm(metadata_sequence_dir / "frame.pgm", 2, 2, {1000, 1000, 1000, 1000});
        const auto write_metadata = [&](const std::string& line_end, const std::string& rows) {
            std::ofstream out(metadata_sequence_dir / "recording.csv", std::ios::binary);
            out << "filename,frame_index,sensor_timestamp_ticks,arrival_monotonic_ns"
                << line_end << rows;
        };
        write_metadata("\r\n", "frame.pgm,17,2002155,123456789\r\n\r\n");
        PgmSequenceSource crlf_sequence(metadata_sequence_dir);
        require(crlf_sequence.next().has_value() &&
                crlf_sequence.current_metadata().has_value() &&
                crlf_sequence.current_metadata()->frame_index == 17 &&
                crlf_sequence.current_metadata()->sensor_timestamp_ticks == 2002155U &&
                crlf_sequence.current_metadata()->arrival_monotonic_ns == 123456789ULL,
                "Windows CRLF recording metadata must load");
        for (const std::string bad_rows : {
                "frame.pgm,-1,1,1\n",
                "frame.pgm,17,1,-1\n",
                "frame.pgm,17,1,1,\n",
                "frame.pgm,17,1,1\nframe.pgm,18,2,2\n"}) {
            write_metadata("\n", bad_rows);
            bool rejected_metadata = false;
            try {
                const PgmSequenceSource malformed(metadata_sequence_dir);
            } catch (const std::runtime_error&) {
                rejected_metadata = true;
            }
            require(rejected_metadata, "invalid or duplicate recording metadata must be rejected");
        }

        const auto invalid_metadata_path = metadata_sequence_dir / "recording.csv";
        std::filesystem::remove(invalid_metadata_path);
        std::error_code unavailable_symlink;
        std::filesystem::create_symlink(invalid_metadata_path.filename(), invalid_metadata_path,
                                        unavailable_symlink);
        if (!unavailable_symlink) {
            bool reported_metadata_io_error = false;
            try {
                const PgmSequenceSource unreadable_metadata(metadata_sequence_dir);
            } catch (const std::runtime_error& error) {
                reported_metadata_io_error =
                    std::string(error.what()).find("Cannot inspect recording metadata") !=
                    std::string::npos;
            }
            require(reported_metadata_io_error, "metadata I/O error must not look like missing metadata");
        }

        const std::string filename_with_punctuation = "sample, \"turn\".pgm";
        const auto quoted_name = csv_field(filename_with_punctuation);
        require(csv_field("plain.pgm") == "plain.pgm" &&
                quoted_name == "\"sample, \"\"turn\"\".pgm\"",
                "CSV must preserve ordinary fields and quote commas and quotes");
        const auto csv_round_trip = parse_csv_row("1," + quoted_name + ",occluded,,\r");
        require(csv_round_trip && *csv_round_trip == std::vector<std::string>{
                    "1", filename_with_punctuation, "occluded", "", ""},
                "CSV reader must round-trip filename and trailing empty fields");
        require(!parse_csv_row("1,\"broken") && !parse_csv_row("1,\"x\"junk"),
                "CSV reader must reject malformed quotes");
        bool rejected_multiline_name = false;
        try {
            (void)csv_field("two\nlines.pgm");
        } catch (const std::invalid_argument&) {
            rejected_multiline_name = true;
        }
        require(rejected_multiline_name, "multiline filenames must be rejected explicitly");

        const auto bad_sequence_dir = sequence_dir / "bad_dimensions";
        std::filesystem::create_directories(bad_sequence_dir);
        write_pgm(bad_sequence_dir / "frame_0001.pgm", 2, 2, {1000, 1000, 1000, 1000});
        write_pgm(bad_sequence_dir / "frame_0002.pgm", 3, 2, {1000, 1000, 1000, 1000, 1000, 1000});
        PgmSequenceSource bad_sequence(bad_sequence_dir);
        require(bad_sequence.next().has_value(), "first dimension-check frame");
        bool rejected_dimension_change = false;
        try {
            (void)bad_sequence.next();
        } catch (const std::runtime_error&) {
            rejected_dimension_change = true;
        }
        require(rejected_dimension_change,
                "sequence should reject a frame whose dimensions differ from the first frame");

        const auto empty_sequence_dir = sequence_dir / "empty";
        std::filesystem::create_directories(empty_sequence_dir);
        bool rejected_empty_sequence = false;
        try {
            PgmSequenceSource empty_sequence(empty_sequence_dir);
        } catch (const std::invalid_argument&) {
            rejected_empty_sequence = true;
        }
        require(rejected_empty_sequence, "empty sequence directories should be rejected");

        // Common tracking contract validation.
        TrackedPoint observed_head{
            TrackId::Head, Point3f{0.0F, 1.6F, 2.0F}, 0.95F, 1'000'000'000ULL,
            TrackingState::Observed
        };
        require(valid_tracked_point(observed_head), "valid observed point should pass validation");

        const TrackedPoint fallback_head{
            TrackId::Head, Point3f{0.0F, -0.2F, 2.0F}, 0.9F,
            1'100'000'000ULL, TrackingState::Observed
        };
        const TrackedPoint predicted_skeleton_head{
            TrackId::Head, Point3f{0.1F, -0.2F, 2.0F}, 0.95F,
            1'133'000'000ULL, TrackingState::Predicted
        };
        const auto observed_depth_head_wins = prefer_tracked_point(
            fallback_head, predicted_skeleton_head);
        require(observed_depth_head_wins.state == TrackingState::Observed &&
                std::abs(observed_depth_head_wins.position_m.x) < 1e-6F,
                "an observed depth head must beat a predicted skeleton head");

        const TrackedPoint lost_skeleton_head{
            TrackId::Head, Point3f{}, 0.0F,
            1'166'000'000ULL, TrackingState::Lost
        };
        const auto head_fallback_survives = prefer_tracked_point(
            fallback_head, lost_skeleton_head);
        require(head_fallback_survives.state == TrackingState::Observed &&
                std::abs(head_fallback_survives.position_m.z - 2.0F) < 1e-6F,
                "a lost skeleton head must not erase a valid depth fallback");

        const TrackedPoint fallback_left_hand{
            TrackId::LeftHand, Point3f{0.1F, 0.2F, 1.5F}, 0.8F,
            1'100'000'000ULL, TrackingState::Observed
        };
        const TrackedPoint lost_skeleton_left_hand{
            TrackId::LeftHand, Point3f{}, 0.0F,
            1'133'000'000ULL, TrackingState::Lost
        };
        const auto preserved_fallback = prefer_tracked_point(
            fallback_left_hand, lost_skeleton_left_hand);
        require(preserved_fallback.state == TrackingState::Observed &&
                std::abs(preserved_fallback.position_m.x - 0.1F) < 1e-6F,
                "a lost skeleton hand must not erase a valid fallback hand");

        const TrackedPoint predicted_skeleton_left_hand{
            TrackId::LeftHand, Point3f{0.3F, 0.2F, 1.5F}, 0.95F,
            1'166'000'000ULL, TrackingState::Predicted
        };
        const auto observed_beats_prediction = prefer_tracked_point(
            fallback_left_hand, predicted_skeleton_left_hand);
        require(observed_beats_prediction.state == TrackingState::Observed &&
                std::abs(observed_beats_prediction.position_m.x - 0.1F) < 1e-6F,
                "an observed fallback should beat a predicted skeleton hand");

        const TrackedPoint observed_skeleton_left_hand{
            TrackId::LeftHand, Point3f{0.4F, 0.2F, 1.5F}, 0.7F,
            1'200'000'000ULL, TrackingState::Observed
        };
        const auto skeleton_reacquires = prefer_tracked_point(
            lost_skeleton_left_hand, observed_skeleton_left_hand);
        require(skeleton_reacquires.state == TrackingState::Observed &&
                std::abs(skeleton_reacquires.position_m.x - 0.4F) < 1e-6F,
                "a valid skeleton hand should recover a lost fallback");

        const TrackedPoint wrong_side_hand{
            TrackId::RightHand, Point3f{0.9F, 0.2F, 1.5F}, 0.9F,
            1'233'000'000ULL, TrackingState::Observed
        };
        const auto mismatched_id_is_rejected = prefer_tracked_point(
            fallback_left_hand, wrong_side_hand);
        require(mismatched_id_is_rejected.id == TrackId::LeftHand &&
                std::abs(mismatched_id_is_rejected.position_m.x - 0.1F) < 1e-6F,
                "hand-track selection must never cross anatomical IDs");
        TrackedHead head_record{observed_head, std::nullopt, 0.0F};
        require(valid_tracked_head(head_record), "head position without orientation should be valid");
        head_record.orientation = Quaternionf{0.0F, 0.0F, 0.0F, 0.0F};
        head_record.orientation_confidence = 0.8F;
        require(!valid_tracked_head(head_record), "zero-length orientation quaternion should be rejected");
        head_record.orientation.reset();
        head_record.orientation_confidence = 0.0F;
        head_record.position.id = TrackId::LeftHand;
        require(!valid_tracked_head(head_record), "head record must carry the Head semantic ID");

        // Anatomical hand IDs are calibrated explicitly and preserved by 3D motion.
        HandIdentityConfig identity_config;
        identity_config.temporal.min_cutoff_hz = 20.0;
        identity_config.temporal.beta = 0.0;
        identity_config.temporal.max_speed_mps = 12.0;
        identity_config.temporal.max_prediction_ns = 200'000'000ULL;
        identity_config.temporal.outlier_gate_m = 0.5;
        identity_config.max_association_distance_m = 0.5F;
        identity_config.ambiguity_margin_m = 0.02F;
        identity_config.max_association_speed_mps = 12.0F;

        bool rejected_low_confidence_calibration = false;
        try {
            HandIdentityTracker calibration_guard(identity_config);
            calibration_guard.calibrate(
                Point3f{-0.30F, 0.0F, 1.5F},
                Point3f{0.30F, 0.0F, 1.5F},
                2'000'000'000ULL, 0.01F);
        } catch (const std::invalid_argument&) {
            rejected_low_confidence_calibration = true;
        }
        require(rejected_low_confidence_calibration,
                "hand calibration must meet the temporal filter's confidence threshold");

        HandIdentityTracker hand_identity(identity_config);
        hand_identity.calibrate(
            Point3f{-0.30F, 0.0F, 1.5F},
            Point3f{0.30F, 0.0F, 1.5F},
            2'000'000'000ULL);

        const auto candidate = [](float x) {
            AnchorCandidate result;
            result.position_m = Point3f{x, 0.0F, 1.5F};
            result.confidence = 0.9F;
            result.depth_mm = 1500;
            result.support_pixels = 20;
            return result;
        };

        // A distractor outside all gates must not discard the only valid observation,
        // both before and after the hidden hand's prediction horizon expires.
        auto partial_config = identity_config;
        partial_config.temporal.max_prediction_ns = 100'000'000ULL;
        partial_config.max_association_distance_m = 0.30F;
        partial_config.max_association_speed_mps = 0.01F;
        for (const bool visible_is_left : {false, true}) {
            for (const bool distractor_first : {false, true}) {
                HandIdentityTracker partial(partial_config);
                partial.calibrate(candidate(-0.25F).position_m, candidate(0.25F).position_m,
                                  2'000'000'000ULL);
                const auto visible = candidate(visible_is_left ? -0.25F : 0.25F);
                const auto distractor = candidate(1.60F);
                const std::vector pair = distractor_first
                    ? std::vector{distractor, visible} : std::vector{visible, distractor};
                for (const auto timestamp : {2'060'000'000ULL, 2'120'000'000ULL}) {
                    const auto tracked = partial.update(pair, timestamp);
                    const auto& seen = visible_is_left ? tracked.left_hand : tracked.right_hand;
                    const auto& hidden = visible_is_left ? tracked.right_hand : tracked.left_hand;
                    require(seen.state == TrackingState::Observed &&
                            seen.id == (visible_is_left ? TrackId::LeftHand : TrackId::RightHand) &&
                            std::abs(seen.position_m.x - visible.position_m.x) < 1e-6F,
                            "one gated hand must stay observed despite an out-of-gate distractor");
                    const auto hidden_state = timestamp == 2'060'000'000ULL
                        ? TrackingState::Predicted : TrackingState::Lost;
                    require(hidden.state == hidden_state && tracked.identity_ambiguous,
                            "a rejected distractor must not update the hidden hand");
                }
            }
        }
        // A detection the temporal filter cannot accept must not compete for a hand ID.
        auto confidence_config = partial_config;
        confidence_config.temporal.min_measurement_confidence = 0.60F;
        const auto track_once = [&](std::vector<AnchorCandidate> detections) {
            HandIdentityTracker tracker(confidence_config);
            tracker.calibrate(candidate(-0.25F).position_m, candidate(0.25F).position_m,
                              2'000'000'000ULL);
            return tracker.update(detections, 2'033'000'000ULL);
        };
        for (const bool left : {false, true}) {
            auto weak = candidate(left ? -0.25F : 0.25F);
            weak.confidence = 0.45F;
            auto strong = candidate(left ? -0.18F : 0.18F);
            // The threshold is inclusive, matching the temporal filter.
            strong.confidence = confidence_config.temporal.min_measurement_confidence;
            const auto control = track_once({strong});
            const auto& expected = left ? control.left_hand : control.right_hand;
            require(expected.state == TrackingState::Observed && !control.identity_ambiguous,
                    "an isolated detection at the confidence threshold must be observed");
            for (const bool weak_first : {false, true}) {
                const auto mixed = track_once(weak_first ? std::vector{weak, strong}
                                                         : std::vector{strong, weak});
                const auto& seen = left ? mixed.left_hand : mixed.right_hand;
                const auto& hidden = left ? mixed.right_hand : mixed.left_hand;
                require(seen.state == TrackingState::Observed && seen.id == expected.id &&
                        std::abs(seen.position_m.x - expected.position_m.x) < 1e-6F &&
                        hidden.state == TrackingState::Predicted && !mixed.identity_ambiguous,
                        "a subthreshold candidate must not steal or obscure a valid hand");
            }
        }
        auto weak_left = candidate(-0.25F);
        auto weak_right = candidate(0.25F);
        weak_left.confidence = weak_right.confidence = 0.45F;
        const auto empty = track_once({});
        const auto rejected = track_once({weak_left, weak_right});
        require(rejected.left_hand.state == empty.left_hand.state &&
                rejected.right_hand.state == empty.right_hand.state &&
                rejected.identity_ambiguous == empty.identity_ambiguous,
                "two subthreshold candidates must behave like an empty frame");

        const auto preserve_temporal_match = [&](std::vector<AnchorCandidate> detections) {
            HandIdentityTracker tracker;
            tracker.calibrate(candidate(-0.30F).position_m, candidate(0.30F).position_m,
                              2'000'000'000ULL);
            return tracker.update(detections, 2'033'000'000ULL);
        };
        const auto valid_right = candidate(0.11F);
        const auto outlier = candidate(0.72F);
        const auto lone = preserve_temporal_match({valid_right});
        require(lone.right_hand.state == TrackingState::Observed,
                "control: right-only temporal match");
        for (const bool reverse : {false, true}) {
            const auto pair = preserve_temporal_match(reverse ? std::vector{outlier, valid_right}
                                                             : std::vector{valid_right, outlier});
            require(pair.left_hand.state == TrackingState::Predicted &&
                    pair.right_hand.state == TrackingState::Observed &&
                    std::abs(pair.right_hand.position_m.x - lone.right_hand.position_m.x) < 1e-6F,
                    "temporally rejected full assignment must keep a usable single observation");
        }
        const auto rejected_pair = preserve_temporal_match({candidate(-0.75F), candidate(0.75F)});
        const auto missing_pair = preserve_temporal_match({});
        require(rejected_pair.left_hand.state == missing_pair.left_hand.state &&
                rejected_pair.right_hand.state == missing_pair.right_hand.state &&
                rejected_pair.left_hand.position_confidence == missing_pair.left_hand.position_confidence &&
                rejected_pair.right_hand.position_confidence == missing_pair.right_hand.position_confidence &&
                rejected_pair.identity_ambiguous && !missing_pair.identity_ambiguous,
                "temporal outliers must not update either filter");

        // Two detections of one small 3D region cannot establish two hands.
        const auto close_detection = [](float x, float z = 1.5F) {
            AnchorCandidate result;
            result.position_m = {x, 0.0F, z};
            result.confidence = 0.9F;
            return result;
        };
        for (const bool left : {false, true}) {
            for (const bool reverse : {false, true}) {
                HandIdentityTracker close_cluster;
                close_cluster.calibrate({-0.30F, 0.0F, 1.5F}, {0.30F, 0.0F, 1.5F},
                                        2'000'000'000ULL);
                const auto near = close_detection(left ? -0.07F : 0.07F);
                const auto far = close_detection(left ? -0.04F : 0.04F);
                const auto tracked = close_cluster.update(
                    reverse ? std::vector{far, near} : std::vector{near, far}, 2'033'000'000ULL);
                const auto& seen = left ? tracked.left_hand : tracked.right_hand;
                const auto& hidden = left ? tracked.right_hand : tracked.left_hand;
                require(seen.state == TrackingState::Observed &&
                        hidden.state == TrackingState::Predicted && !tracked.identity_ambiguous,
                        "a merged 3D cluster must update only its unambiguous hand");
            }
        }

        // Two clearly matched trajectories must still update as they get close.
        HandIdentityTracker close_tracks;
        close_tracks.calibrate({-0.15F, 0.0F, 1.5F}, {0.15F, 0.0F, 1.5F},
                               2'000'000'000ULL);
        TimestampNs close_time = 2'000'000'000ULL;
        for (const float x : {0.105F, 0.060F, 0.015F}) {
            close_time += 33'000'000ULL;
            const auto tracked = close_tracks.update({close_detection(-x), close_detection(x)},
                                                    close_time);
            require(tracked.left_hand.state == TrackingState::Observed &&
                    tracked.right_hand.state == TrackingState::Observed &&
                    !tracked.identity_ambiguous,
                    "two independently matched hands must survive a close approach");
        }

        HandIdentityTracker distinct_depths;
        const auto first_depth = close_detection(-0.01F, 1.42F);
        const auto second_depth = close_detection(0.01F, 1.58F);
        distinct_depths.calibrate(first_depth.position_m, second_depth.position_m, 2'000'000'000ULL);
        const auto depth_pair = distinct_depths.update({second_depth, first_depth}, 2'033'000'000ULL);
        require(depth_pair.left_hand.state == TrackingState::Observed &&
                depth_pair.right_hand.state == TrackingState::Observed &&
                !depth_pair.identity_ambiguous,
                "same-screen hands separated in depth must remain independent");

        HandIdentityTracker overlapping(partial_config);
        overlapping.calibrate(candidate(-0.25F).position_m, candidate(0.25F).position_m,
                              2'000'000'000ULL);
        const auto tied = overlapping.update({candidate(0.0F), candidate(1.60F)},
                                             2'033'000'000ULL);
        require(tied.identity_ambiguous && tied.left_hand.state == TrackingState::Predicted &&
                tied.right_hand.state == TrackingState::Predicted,
                "a candidate equally plausible for both hands must not update either ID");
        const auto single = overlapping.update({candidate(-0.16F), candidate(1.60F)},
                                               2'066'000'000ULL);
        require(single.left_hand.state == TrackingState::Observed &&
                single.right_hand.state == TrackingState::Predicted,
                "a unique match must update only one track");

        // Candidate order is deliberately right then left.
        const auto before_crossing = hand_identity.update(
            {candidate(0.15F), candidate(-0.15F)}, 2'033'000'000ULL);
        require(before_crossing.left_hand.id == TrackId::LeftHand &&
                before_crossing.right_hand.id == TrackId::RightHand,
                "hand IDs should follow the calibration, not candidate vector order");

        // The hands pass each other; the input order is again reversed.
        const auto after_crossing = hand_identity.update(
            {candidate(-0.30F), candidate(0.30F)}, 2'099'000'000ULL);
        require(!after_crossing.identity_ambiguous,
                "motion prediction should disambiguate a normal hand crossing");
        require(after_crossing.left_hand.id == TrackId::LeftHand &&
                after_crossing.right_hand.id == TrackId::RightHand,
                "semantic hand IDs should remain stable through a crossing");
        require(after_crossing.left_hand.position_m.x > after_crossing.right_hand.position_m.x,
                "left-hand track should follow the calibrated left hand after it crosses image centre");

        const auto ambiguous_pair = hand_identity.update(
            {candidate(0.0F)}, 2'132'000'000ULL);
        require(ambiguous_pair.identity_ambiguous,
                "a single candidate equidistant from both predicted hands must be marked ambiguous");

        const auto lost_pair = hand_identity.update({}, 2'400'000'001ULL);
        require(lost_pair.left_hand.state == TrackingState::Lost &&
                lost_pair.right_hand.state == TrackingState::Lost,
                "both hand tracks should expire after the bounded prediction horizon");

        const auto post_loss_candidates = hand_identity.update(
            {candidate(-0.25F), candidate(0.25F)}, 2'433'000'001ULL);
        require(post_loss_candidates.identity_ambiguous,
                "identity should not be guessed after both tracks have expired");
        require(post_loss_candidates.left_hand.state == TrackingState::Lost &&
                post_loss_candidates.right_hand.state == TrackingState::Lost,
                "expired hand tracks must stay lost until explicit recalibration");

        hand_identity.calibrate(
            Point3f{-0.25F, 0.0F, 1.5F},
            Point3f{0.25F, 0.0F, 1.5F},
            2'466'000'001ULL);
        require(hand_identity.calibrated(), "explicit recalibration should restore hand identity tracking");

        bool rejected_close_calibration = false;
        try {
            hand_identity.calibrate(
                Point3f{0.0F, 0.0F, 1.5F},
                Point3f{0.01F, 0.0F, 1.5F},
                2'499'000'001ULL);
        } catch (const std::invalid_argument&) {
            rejected_close_calibration = true;
        }
        require(rejected_close_calibration,
                "hand identity calibration should require distinct anatomical hand positions");

        // Full detector -> calibrated hand IDs -> temporal tracking pipeline.
        DepthTrackingConfig pipeline_config;
        pipeline_config.detection = anchor_config;
        pipeline_config.head_temporal.min_cutoff_hz = 20.0;
        pipeline_config.head_temporal.beta = 0.0;
        pipeline_config.hand_identity = identity_config;
        DepthTrackingPipeline pipeline(pipeline_config);

        const Point3f calibrated_left = anchors.hands[0].position_m;
        const Point3f calibrated_right = anchors.hands[1].position_m;
        pipeline.calibrate_hands(calibrated_left, calibrated_right, 3'000'000'000ULL);
        const auto pipeline_frame = pipeline.process(
            person, person_intrinsics, 3'033'000'000ULL);
        require(pipeline_frame.body_found, "tracking pipeline should expose body detection state");
        require(pipeline_frame.body_bounds_valid && pipeline_frame.body_area > 0,
                "tracking pipeline should expose person bounds and pixel area for the GUI");
        require(pipeline_frame.hand_candidates.size() == 2,
                "tracking pipeline should preserve unordered hand proposals for the GUI");
        require(pipeline_frame.head.position.state == TrackingState::Observed,
                "tracking pipeline should output an observed head point");
        require(pipeline_frame.left_hand.state == TrackingState::Observed &&
                pipeline_frame.right_hand.state == TrackingState::Observed,
                "calibrated hand pipeline should output both observed semantic tracks");
        require(pipeline_frame.left_hand.id == TrackId::LeftHand &&
                pipeline_frame.right_hand.id == TrackId::RightHand,
                "pipeline should preserve semantic hand IDs");
        require(!pipeline_frame.hand_identity_ambiguous,
                "well-separated calibrated hands should not be ambiguous");
        require(std::isfinite(pipeline_frame.depth_anchor_detector_ms) &&
                pipeline_frame.depth_anchor_detector_ms >= 0.0F,
                "depth anchor detector timing should be finite and non-negative");
        require(std::isfinite(pipeline_frame.onlykinect_input_conversion_ms) &&
                std::isfinite(pipeline_frame.onlykinect_detector_ms) &&
                std::isfinite(pipeline_frame.onlykinect_estimator_ms) &&
                std::isfinite(pipeline_frame.onlykinect_total_ms) &&
                pipeline_frame.onlykinect_input_conversion_ms >= 0.0F &&
                pipeline_frame.onlykinect_detector_ms >= 0.0F &&
                pipeline_frame.onlykinect_estimator_ms >= 0.0F &&
                pipeline_frame.onlykinect_total_ms >= 0.0F,
                "OnlyKinect stage timings should be finite and non-negative");
        require(std::isfinite(pipeline_frame.pipeline_total_ms) &&
                pipeline_frame.pipeline_total_ms >= pipeline_frame.depth_anchor_detector_ms,
                "end-to-end pipeline timing should include the anchor detector");

        // Run the same depth frame through the production pipeline. The second
        // proposal is deliberately far from its calibrated track, but the head is not.
        DepthTrackingPipeline partial_pipeline(pipeline_config);
        auto hidden_calibration = calibrated_right;
        hidden_calibration.x += 5.0F;
        partial_pipeline.calibrate_hands(calibrated_left, hidden_calibration, 3'000'000'000ULL);
        const auto partial_frame = partial_pipeline.process(
            person, person_intrinsics, 3'033'000'000ULL);
        require(!partial_frame.upper_body.anatomical_sides_valid &&
                partial_frame.hand_candidates.size() == 2,
                "the synthetic scene must exercise the geometry-only association path");
        require(partial_frame.left_hand.state == TrackingState::Observed &&
                partial_frame.right_hand.state == TrackingState::Predicted,
                "pipeline must retain a visible hand without matching the false candidate");
        require(partial_frame.head.position.id == TrackId::Head &&
                partial_frame.head.position.state == TrackingState::Observed &&
                partial_frame.head.position.position_m.x == pipeline_frame.head.position.position_m.x &&
                partial_frame.head.position.position_m.y == pipeline_frame.head.position.position_m.y &&
                partial_frame.head.position.position_m.z == pipeline_frame.head.position.position_m.z,
                "hand association must not change head position or tracking state");

        // Exercise both production sources on the same synthetic frame. A floor
        // and a little depth variation let the vendored CPU skeleton lock onto
        // the silhouette instead of classifying a flat cutout as background.
        DepthFrame fusion_scene{640, 480, std::vector<std::uint16_t>(640 * 480, 0)};
        const CameraIntrinsics fusion_intrinsics{575.0F, 575.0F, 320.0F, 240.0F};
        for (std::size_t y = 241; y < fusion_scene.height; ++y) {
            const auto floor_mm = 517'500U / (y - 240);
            if (floor_mm <= 4500U) {
                std::fill_n(fusion_scene.depth_mm.begin() + y * fusion_scene.width,
                            fusion_scene.width, static_cast<std::uint16_t>(floor_mm));
            }
        }
        const auto fusion_rect = [&fusion_scene](int x0, int y0, int x1, int y1, int z) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const int contour = static_cast<int>(
                        25.0 * std::sin(x * 0.06) + 24.0 * std::sin(y * 0.04));
                    fusion_scene.depth_mm[static_cast<std::size_t>(y) * fusion_scene.width +
                                          static_cast<std::size_t>(x)] =
                        static_cast<std::uint16_t>(z + contour);
                }
            }
        };
        fusion_rect(295, 36, 345, 99, 2350);   // head
        fusion_rect(305, 95, 335, 116, 2360);  // neck
        fusion_rect(265, 110, 375, 291, 2360); // torso
        fusion_rect(265, 290, 309, 458, 2390); // legs
        fusion_rect(330, 290, 375, 458, 2390);
        fusion_rect(210, 190, 265, 223, 2360); // arms
        fusion_rect(375, 190, 430, 223, 2360);
        DepthTrackingPipeline fusion_pipeline;
        TimestampNs fusion_timestamp = 4'000'000'000ULL;
        DepthTrackingFrame aligned;
        for (int frame = 0; frame < 8; ++frame) {
            aligned = fusion_pipeline.process(fusion_scene, fusion_intrinsics, fusion_timestamp);
            fusion_timestamp += 33'000'000ULL;
        }
        require(aligned.upper_body.anatomical_sides_valid &&
                aligned.left_hand.state == TrackingState::Observed &&
                aligned.right_hand.state == TrackingState::Observed &&
                aligned.hand_candidates.size() == 2 &&
                !aligned.hand_identity_ambiguous,
                "synthetic scene must lock both skeleton chains and expose two depth candidates");
        auto image_left = aligned.hand_candidates[0].position_m;
        auto image_right = aligned.hand_candidates[1].position_m;
        if (image_left.x > image_right.x) {
            std::swap(image_left, image_right);
        }
        // Simulate one unavailable fallback hand and one still associated to
        // the opposite identity. OnlyKinect still sees both arm chains.
        auto hidden_geometry = image_right;
        hidden_geometry.z += 1.0F;
        fusion_pipeline.calibrate_hands(image_left, hidden_geometry, fusion_timestamp - 1);
        const auto conflict = fusion_pipeline.process(fusion_scene, fusion_intrinsics, fusion_timestamp);
        require(conflict.upper_body.anatomical_sides_valid &&
                conflict.upper_body.left_hand.point.state == TrackingState::Observed &&
                conflict.upper_body.right_hand.point.state == TrackingState::Observed,
                "synthetic conflict must include two fresh skeleton observations");
        require(conflict.left_hand.id == TrackId::LeftHand &&
                conflict.left_hand.timestamp_ns == fusion_timestamp &&
                conflict.left_hand.state == TrackingState::Lost &&
                conflict.left_hand.position_confidence == 0.0F &&
                valid_tracked_point(conflict.left_hand),
                "a disputed fresh hand measurement must not be published");
        require(conflict.right_hand.id == TrackId::RightHand &&
                conflict.right_hand.timestamp_ns == fusion_timestamp &&
                conflict.right_hand.state == TrackingState::Predicted &&
                valid_tracked_point(conflict.right_hand) &&
                std::abs(conflict.right_hand.position_m.x - hidden_geometry.x) < 1e-6F &&
                std::abs(conflict.right_hand.position_m.y - hidden_geometry.y) < 1e-6F &&
                std::abs(conflict.right_hand.position_m.z - hidden_geometry.z) < 1e-6F,
                "retain only the existing bounded prediction for the other hand");
        require(conflict.hand_identity_ambiguous,
                "fusing independently observed hands must not hide an opposing-side conflict");
        require(conflict.head.position.id == TrackId::Head &&
                conflict.head.position.state == TrackingState::Observed,
                "a hand-identity conflict must not obscure the head");

        fusion_timestamp += 33'000'000ULL;
        fusion_pipeline.calibrate_hands(image_right, image_left, fusion_timestamp - 1);
        const auto recovered = fusion_pipeline.process(fusion_scene, fusion_intrinsics, fusion_timestamp);
        require(recovered.left_hand.state == TrackingState::Observed &&
                recovered.right_hand.state == TrackingState::Observed &&
                !recovered.hand_identity_ambiguous,
                "the hand-identity flag must recover when the observed sources agree");

        const DepthFrame blank_depth{fusion_scene.width, fusion_scene.height,
                                     std::vector<std::uint16_t>(fusion_scene.depth_mm.size(), 0)};
        const auto predicted_gap = fusion_pipeline.process(
            blank_depth, fusion_intrinsics, fusion_timestamp + 33'000'000ULL);
        require(predicted_gap.left_hand.state == TrackingState::Predicted &&
                predicted_gap.right_hand.state == TrackingState::Predicted &&
                !predicted_gap.hand_identity_ambiguous,
                "a short gap without conflicting observations must still allow prediction");

        DepthTrackingPipeline timestamp_pipeline(pipeline_config);
        timestamp_pipeline.calibrate_hands(calibrated_left, calibrated_right, 10'000'000'000ULL);
        bool rejected_stale_frame = false;
        try {
            (void)timestamp_pipeline.process(person, person_intrinsics, 9'990'000'000ULL);
        } catch (const std::invalid_argument&) {
            rejected_stale_frame = true;
        }
        require(rejected_stale_frame, "a frame older than hand calibration must be rejected");
        const DepthFrame blank{person.width, person.height,
                               std::vector<std::uint16_t>(person.depth_mm.size(), 0)};
        const auto after_rejection =
            timestamp_pipeline.process(blank, person_intrinsics, 10'033'000'000ULL);
        require(after_rejection.head.position.state == TrackingState::Lost,
                "rejected old frames must not seed the head filter");
        timestamp_pipeline.reset();
        const auto fresh = timestamp_pipeline.process(person, person_intrinsics, 1'000'000'000ULL);
        require(fresh.head.position.state == TrackingState::Observed,
                "reset must accept a new timestamp sequence");

        DepthTrackingConfig reset_config;
        reset_config.detection = anchor_config;
        reset_config.detection.min_body_area = person.width * person.height + 1U;
        DepthTrackingPipeline reset_pipeline(reset_config);
        reset_pipeline.reset();
        const auto reset_frame = reset_pipeline.process(
            person, person_intrinsics, 3'066'000'000ULL);
        require(!reset_frame.body_found,
                "pipeline reset should preserve custom detector configuration");

        // One Euro filtering, short-gap prediction, expiration, and reacquisition.
        TemporalFilterConfig temporal_config;
        temporal_config.min_cutoff_hz = 1.0;
        temporal_config.beta = 0.02;
        temporal_config.max_prediction_ns = 200'000'000ULL;
        TemporalPointTracker penalty(TrackId::Head);
        (void)penalty.update({0, 0, 1.5F}, 1.0F, 1'000'000'000ULL);
        const auto restored = penalty.update({1, 0, 1.5F}, 0.8F, 1'300'000'000ULL);
        const auto skipped = penalty.miss(1'316'000'000ULL);
        require(restored.state == TrackingState::Observed &&
                skipped.state == TrackingState::Predicted &&
                std::abs(restored.position_confidence - 0.6F) < 1e-6F &&
                skipped.position_confidence < restored.position_confidence,
                "missing frame must decay the published reacquisition confidence");
        const auto initialized_again = penalty.update({2, 0, 1.5F}, 0.8F, 1'950'000'000ULL);
        require(initialized_again.state == TrackingState::Observed &&
                initialized_again.position_m.x == 2.0F &&
                initialized_again.position_confidence == 0.8F,
                "reinitialization after a long gap must accept a fresh measurement at full confidence");

        TemporalPointTracker sparse_timing(TrackId::Head, temporal_config);
        TemporalPointTracker explicit_loss(TrackId::Head, temporal_config);
        for (auto* tracker : {&sparse_timing, &explicit_loss}) {
            (void)tracker->update({0.0F, 0.0F, 1.5F}, 1.0F, 1'000'000'000ULL);
            (void)tracker->update({0.10F, 0.0F, 1.5F}, 1.0F, 1'033'000'000ULL);
        }
        require(explicit_loss.miss(1'300'000'000ULL).state == TrackingState::Lost,
                "control path must explicitly expire its prediction");
        const auto sparse_resume = sparse_timing.update({2.0F, 0.0F, 1.5F}, 1.0F, 1'333'000'000ULL);
        const auto explicit_resume = explicit_loss.update({2.0F, 0.0F, 1.5F}, 1.0F, 1'333'000'000ULL);
        require(sparse_resume.state == TrackingState::Observed &&
                std::abs(sparse_resume.position_m.x - explicit_resume.position_m.x) < 1e-5F,
                "short reacquisition must use the same horizon anchor with or without a miss frame");

        TemporalPointTracker hand_tracker(TrackId::LeftHand, temporal_config);
        const auto first_hand = hand_tracker.update(Point3f{0.0F, 0.0F, 1.5F}, 1.0F, 1'000'000'000ULL);
        require(first_hand.state == TrackingState::Observed &&
                first_hand.id == TrackId::LeftHand && valid_tracked_point(first_hand),
                "first hand observation should initialize its semantic track");
        const auto second_hand = hand_tracker.update(Point3f{0.10F, 0.0F, 1.5F}, 0.9F, 1'033'000'000ULL);
        require(second_hand.state == TrackingState::Observed &&
                second_hand.position_m.x > 0.0F && second_hand.position_m.x < 0.10F,
                "One Euro filter should smooth a moving position");
        const auto predicted_hand = hand_tracker.miss(1'066'000'000ULL);
        require(predicted_hand.state == TrackingState::Predicted &&
                predicted_hand.position_confidence > 0.0F &&
                predicted_hand.position_confidence < second_hand.position_confidence &&
                valid_tracked_point(predicted_hand),
                "brief missing detection should produce a lower-confidence prediction");
        const auto lost_hand = hand_tracker.miss(1'300'000'001ULL);
        require(lost_hand.state == TrackingState::Lost && lost_hand.position_confidence == 0.0F &&
                valid_tracked_point(lost_hand),
                "prediction should expire beyond its configured horizon");
        const auto reacquired_hand = hand_tracker.update(
            Point3f{2.0F, 0.0F, 1.5F}, 0.8F, 1'333'000'000ULL);
        const double reacquisition_step = std::sqrt(
            std::pow(static_cast<double>(reacquired_hand.position_m.x - lost_hand.position_m.x), 2.0) +
            std::pow(static_cast<double>(reacquired_hand.position_m.y - lost_hand.position_m.y), 2.0) +
            std::pow(static_cast<double>(reacquired_hand.position_m.z - lost_hand.position_m.z), 2.0));
        require(reacquired_hand.state == TrackingState::Observed &&
                reacquisition_step <= temporal_config.reacquisition_max_step_m + 1e-5,
                "reacquisition should move toward a new detection with a bounded first step");

        const auto blended_hand = hand_tracker.update(
            Point3f{2.0F, 0.0F, 1.5F}, 0.8F, 1'366'000'000ULL);
        require(blended_hand.state == TrackingState::Observed &&
                std::abs(blended_hand.position_m.x - 2.0F) <
                std::abs(reacquired_hand.position_m.x - 2.0F),
                "successive observations should blend the reacquired point toward its new position");

        require(std::abs(blended_hand.position_m.x - reacquired_hand.position_m.x) <=
                    temporal_config.reacquisition_max_step_m + 1e-5F,
                "each blended reacquisition step must stay bounded");

        const auto rejected_outlier = hand_tracker.update(
            Point3f{50.0F, 0.0F, 1.5F}, 1.0F, 1'399'000'000ULL);
        require(rejected_outlier.state == TrackingState::Predicted &&
                rejected_outlier.position_confidence < blended_hand.position_confidence &&
                rejected_outlier.position_m.x < 1.0F,
                "implausible measurement jump should be rejected without a position teleport");

        bool rejected_non_monotonic_time = false;
        try {
            (void)hand_tracker.miss(1'399'000'000ULL);
        } catch (const std::invalid_argument&) {
            rejected_non_monotonic_time = true;
        }
        require(rejected_non_monotonic_time, "duplicate timestamps should be rejected");

        bool rejected_bad_filter_config = false;
        try {
            TemporalFilterConfig invalid_config;
            invalid_config.max_speed_mps = 0.0;
            TemporalPointTracker invalid_tracker(TrackId::Head, invalid_config);
        } catch (const std::invalid_argument&) {
            rejected_bad_filter_config = true;
        }
        require(rejected_bad_filter_config, "invalid temporal filter configuration should be rejected");

        // Backward compatibility: old recordings called the raw device ticks milliseconds.
        {
            std::ofstream metadata(sequence_dir / "recording.csv", std::ios::trunc);
            metadata << "filename,frame_index,sensor_timestamp_ms,arrival_monotonic_ns\n"
                     << "depth_000001.pgm,17,4294000000,123456789\n"
                     << "depth_000002.pgm,18,1000000,156789123\n";
        }
        PgmSequenceSource legacy_sequence(sequence_dir);
        require(legacy_sequence.next().has_value() &&
                legacy_sequence.current_metadata().has_value() &&
                legacy_sequence.current_metadata()->sensor_timestamp_ticks == 4294000000U,
                "legacy recording metadata should preserve raw Kinect device ticks");
        require(legacy_sequence.next().has_value() &&
                legacy_sequence.current_metadata()->sensor_timestamp_ticks == 1000000U,
                "legacy metadata should preserve the raw tick value across device-clock wrap");

        std::filesystem::remove_all(sequence_dir);

        std::cout << "core tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
