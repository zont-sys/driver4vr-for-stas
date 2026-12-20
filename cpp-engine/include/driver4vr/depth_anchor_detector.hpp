#pragma once

#include "driver4vr/depth_frame.hpp"
#include "driver4vr/depth_processing.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace driver4vr {

struct AnchorCandidate {
    Point3f position_m{};
    float center_x_px{};
    float center_y_px{};
    std::uint16_t depth_mm{};
    std::size_t support_pixels{};
    float confidence{};
};

struct DepthAnchorConfig {
    SegmentationConfig segmentation{350, 4500, 1, 307200};
    std::size_t min_body_area{500};
    std::size_t min_head_pixels{20};
    std::size_t min_hand_pixels{8};
    std::size_t max_hand_candidates{2};
    float head_top_fraction{0.26F};
    float head_half_width_fraction{0.22F};
    float head_exclusion_half_width_fraction{0.18F};
    float hand_bottom_fraction{0.88F};
    float hand_patch_radius_fraction{0.035F};
    float hand_nms_radius_fraction{0.10F};
};

struct DepthAnchorCandidates {
    std::optional<AnchorCandidate> head;
    std::vector<AnchorCandidate> hands; // unordered; semantic IDs are assigned later
    std::size_t body_area{};
    bool body_bounds_valid{false};
    std::size_t body_min_x_px{};
    std::size_t body_min_y_px{};
    std::size_t body_max_x_px{};
    std::size_t body_max_y_px{};
    float body_width_mm{};
    float body_height_mm{};
    float body_depth_mm{};
    std::size_t scene_plane_count{};
    bool floor_geometry_valid{false};
    bool head_profile_used{false};
    int head_profile_stage{};
    int head_profile_neck_band{-1};
    int head_profile_shoulders_band{-1};
    float head_profile_cap_width_mm{};
    float head_profile_cap_height_mm{};
    std::size_t head_profile_pixels{};
    bool body_found{false};
};

// Geometry-only proposals from one depth frame. This stage does not assign
// left/right identities and never clips hand search to the region below head.
class DepthAnchorDetector {
public:
    explicit DepthAnchorDetector(DepthAnchorConfig config = {});

    [[nodiscard]] DepthAnchorCandidates detect(
        const DepthFrame& frame,
        const CameraIntrinsics& intrinsics);

private:
    DepthAnchorConfig config_;
    DepthSceneModel scene_model_;
    // Keep the selected torso component stable across adjacent frames. The
    // hint stores only the bounding box, never a full component pixel list.
    std::optional<std::array<std::size_t, 4>> previous_body_bounds_;
    std::size_t previous_frame_width_{};
    std::size_t previous_frame_height_{};
    std::size_t body_selection_misses_{};
};

} // namespace driver4vr
