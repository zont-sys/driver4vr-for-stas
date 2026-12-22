#include "driver4vr/depth_anchor_detector.hpp"

#include "driver4vr/camera_calibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace driver4vr {
namespace {

struct PixelSample {
    float x{};
    float y{};
    std::uint16_t depth{};
};

float median_coordinate(std::vector<float>& values);

struct HeadProfile {
    std::vector<PixelSample> pixels;
    float confidence{};
};

struct HeadProfileDiagnostics {
    int stage{};
    int neck_band{-1};
    int shoulders_band{-1};
    float cap_width_mm{};
    float cap_height_mm{};
    std::size_t metric_samples{};
    std::size_t torso_samples{};
    std::size_t head_pixels{};
};

float dot3(const Point3f& a, const Point3f& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Point3f cross3(const Point3f& a, const Point3f& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Point3f normalize3(const Point3f& value) noexcept {
    const float magnitude = std::sqrt(dot3(value, value));
    if (!(magnitude > 1e-6F)) {
        return {};
    }
    return {value.x / magnitude, value.y / magnitude, value.z / magnitude};
}

std::optional<HeadProfile> detect_head_vertical_profile(
    const DepthFrame& frame,
    const Component2D& body,
    const CameraIntrinsics& intrinsics,
    const DepthSceneModel& scene,
    std::size_t minimum_pixels,
    HeadProfileDiagnostics* diagnostics) {
    if (diagnostics != nullptr) {
        diagnostics->stage = 1;
    }
    if (!scene.floor_valid || scene.planes.empty() ||
        !body.floor_geometry_valid || body.physical_height_mm < 800.0F) {
        return std::nullopt;
    }

    const Point3f up = normalize3(scene.up_normal);
    Point3f lateral = normalize3(cross3(up, Point3f{0.0F, 0.0F, 1.0F}));
    if (std::sqrt(dot3(lateral, lateral)) < 0.5F) {
        lateral = normalize3(cross3(up, Point3f{1.0F, 0.0F, 0.0F}));
    }
    if (std::sqrt(dot3(lateral, lateral)) < 0.5F) {
        return std::nullopt;
    }

    struct MetricPixel {
        PixelSample pixel;
        float lateral_mm{};
        float height_mm{};
    };
    std::vector<MetricPixel> samples;
    samples.reserve(body.pixel_indices.size());

    const auto& floor = scene.planes.front();
    for (const auto pixel_index : body.pixel_indices) {
        if (pixel_index >= frame.depth_mm.size()) {
            continue;
        }
        const auto x = pixel_index % frame.width;
        const auto y = pixel_index / frame.width;
        const auto depth = frame.depth_mm[pixel_index];
        if (depth < 350 || depth > 4500) {
            continue;
        }

        const float z = static_cast<float>(depth);
        const Point3f position{
            (static_cast<float>(x) - intrinsics.cx) * z / intrinsics.fx,
            (static_cast<float>(y) - intrinsics.cy) * z / intrinsics.fy,
            z
        };
        samples.push_back(MetricPixel{
            PixelSample{static_cast<float>(x), static_cast<float>(y), depth},
            dot3(lateral, position),
            dot3(up, position) + floor.offset_mm
        });
    }
    if (diagnostics != nullptr) {
        diagnostics->metric_samples = samples.size();
        diagnostics->stage = 2;
    }
    if (samples.size() < minimum_pixels * 4U) {
        return std::nullopt;
    }

    // Estimate the body centre from the dense middle torso band. This keeps
    // raised arms and hands from shifting the head ROI sideways.
    const float body_height = body.max_height_above_floor_mm -
                              body.min_height_above_floor_mm;
    const float torso_low = body.min_height_above_floor_mm + body_height * 0.38F;
    const float torso_high = body.min_height_above_floor_mm + body_height * 0.72F;
    std::vector<float> torso_lateral;
    torso_lateral.reserve(samples.size() / 4U);
    for (const auto& sample : samples) {
        if (sample.height_mm >= torso_low && sample.height_mm <= torso_high) {
            torso_lateral.push_back(sample.lateral_mm);
        }
    }
    if (diagnostics != nullptr) {
        diagnostics->torso_samples = torso_lateral.size();
        diagnostics->stage = 3;
    }
    if (torso_lateral.size() < minimum_pixels * 2U) {
        return std::nullopt;
    }
    const float body_center = median_coordinate(torso_lateral);
    const float central_half_width = std::clamp(
        body.physical_width_mm * 0.25F, 120.0F, 160.0F);

    float central_top = -std::numeric_limits<float>::max();
    for (const auto& sample : samples) {
        if (std::abs(sample.lateral_mm - body_center) <= central_half_width) {
            central_top = std::max(central_top, sample.height_mm);
        }
    }
    if (diagnostics != nullptr) {
        diagnostics->stage = 4;
    }
    if (!std::isfinite(central_top)) {
        return std::nullopt;
    }

    constexpr float band_height_mm = 30.0F;
    constexpr int band_count = 20;
    std::array<std::vector<float>, band_count> widths;
    for (const auto& sample : samples) {
        const float distance_below_top = central_top - sample.height_mm;
        if (distance_below_top < 0.0F || distance_below_top >= band_height_mm * band_count ||
            std::abs(sample.lateral_mm - body_center) > central_half_width) {
            continue;
        }
        const auto band = static_cast<std::size_t>(
            distance_below_top / band_height_mm);
        widths[band].push_back(sample.lateral_mm);
    }

    std::array<float, band_count> band_min{};
    std::array<float, band_count> band_max{};
    std::array<float, band_count> band_width{};
    band_width.fill(-1.0F);
    for (int band = 0; band < band_count; ++band) {
        auto& values = widths[static_cast<std::size_t>(band)];
        if (values.size() < 3) {
            continue;
        }
        std::sort(values.begin(), values.end());
        const auto low = values.size() >= 8 ? values.size() / 20 : 0U;
        const auto high = values.size() >= 8
            ? values.size() - 1U - values.size() / 20
            : values.size() - 1U;
        band_min[static_cast<std::size_t>(band)] = values[low];
        band_max[static_cast<std::size_t>(band)] = values[high];
        band_width[static_cast<std::size_t>(band)] =
            values[high] - values[low];
    }

    // Head width is measured only in the upper 240 mm. Do not let the
    // torso gradually widen the cap estimate as the scan moves downwards.
    constexpr int head_cap_band_limit = 8;
    float cap_width = 0.0F;
    float neck_width = -1.0F;
    int neck_band = -1;
    int shoulders_band = -1;
    for (int band = 0; band < band_count; ++band) {
        const float width = band_width[static_cast<std::size_t>(band)];
        if (width < 0.0F) {
            continue;
        }

        if (band < head_cap_band_limit) {
            cap_width = std::max(cap_width, width);
        }
        const float cap_height = static_cast<float>(band) * band_height_mm;
        const bool cap_is_big_enough =
            cap_width >= 120.0F && cap_height >= 100.0F;

        if (neck_band < 0) {
            if (cap_is_big_enough && width < cap_width * 0.80F &&
                cap_width - width > 20.0F) {
                neck_band = band;
                neck_width = width;
                continue;
            }
            if (band >= head_cap_band_limit && cap_is_big_enough &&
                width > cap_width * 1.12F && width - cap_width > 35.0F) {
                shoulders_band = band;
                break;
            }
        } else {
            if (width > neck_width * 1.30F && width - neck_width > 45.0F) {
                shoulders_band = band;
                break;
            }
            neck_width = std::min(neck_width, width);
        }
    }

    if (diagnostics != nullptr) {
        diagnostics->stage = 5;
        diagnostics->cap_width_mm = cap_width;
        diagnostics->neck_band = neck_band;
        diagnostics->shoulders_band = shoulders_band;
    }
    if (shoulders_band < 0 || cap_width < 120.0F || cap_width > 280.0F) {
        return std::nullopt;
    }
    const int head_bottom_band = neck_band >= 0 ? neck_band : shoulders_band;
    const float head_height = static_cast<float>(head_bottom_band) * band_height_mm;
    if (diagnostics != nullptr) {
        diagnostics->stage = 6;
        diagnostics->cap_height_mm = head_height;
    }
    if (head_height < 100.0F || head_height > 280.0F) {
        return std::nullopt;
    }

    const int roi_bottom_band = std::min(head_bottom_band, 8);
    float head_left = std::numeric_limits<float>::max();
    float head_right = -std::numeric_limits<float>::max();
    for (int band = 0; band < roi_bottom_band; ++band) {
        if (band_width[static_cast<std::size_t>(band)] < 0.0F) {
            continue;
        }
        head_left = std::min(head_left, band_min[static_cast<std::size_t>(band)]);
        head_right = std::max(head_right, band_max[static_cast<std::size_t>(band)]);
    }
    if (diagnostics != nullptr) {
        diagnostics->stage = 7;
    }
    if (!(head_left < head_right)) {
        return std::nullopt;
    }

    HeadProfile result;
    result.pixels.reserve(minimum_pixels * 8U);
    for (const auto& sample : samples) {
        const float distance_below_top = central_top - sample.height_mm;
        const int band = static_cast<int>(distance_below_top / band_height_mm);
        if (band < 0 || band >= roi_bottom_band ||
            sample.lateral_mm < head_left || sample.lateral_mm > head_right) {
            continue;
        }
        result.pixels.push_back(sample.pixel);
    }
    if (diagnostics != nullptr) {
        diagnostics->head_pixels = result.pixels.size();
        diagnostics->stage = 8;
    }
    if (result.pixels.size() < minimum_pixels) {
        return std::nullopt;
    }

    const float width_score = std::clamp(
        1.0F - std::abs(cap_width - 175.0F) / 140.0F, 0.0F, 1.0F);
    const float height_score = std::clamp(
        1.0F - std::abs(head_height - 180.0F) / 160.0F, 0.0F, 1.0F);
    result.confidence = 0.58F + 0.18F * width_score + 0.14F * height_score;
    if (diagnostics != nullptr) {
        diagnostics->stage = 9;
    }
    return result;
}

std::uint16_t median_depth(std::vector<std::uint16_t>& values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

float median_coordinate(std::vector<float>& values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

AnchorCandidate make_candidate(
    const std::vector<PixelSample>& samples,
    const CameraIntrinsics& intrinsics,
    float confidence) {
    std::vector<std::uint16_t> depths;
    std::vector<float> xs;
    std::vector<float> ys;
    depths.reserve(samples.size());
    xs.reserve(samples.size());
    ys.reserve(samples.size());

    for (const auto& sample : samples) {
        depths.push_back(sample.depth);
        xs.push_back(sample.x);
        ys.push_back(sample.y);
    }

    const auto depth = median_depth(depths);
    const float x = median_coordinate(xs);
    const float y = median_coordinate(ys);
    const float z_m = static_cast<float>(depth) / 1000.0F;

    return AnchorCandidate{
        Point3f{
            (x - intrinsics.cx) * z_m / intrinsics.fx,
            (y - intrinsics.cy) * z_m / intrinsics.fy,
            z_m
        },
        x,
        y,
        depth,
        samples.size(),
        std::clamp(confidence, 0.0F, 1.0F)
    };
}

bool is_boundary_pixel(
    std::size_t x,
    std::size_t y,
    std::size_t width,
    std::size_t height,
    const std::vector<std::uint8_t>& mask) {
    const auto index = y * width + x;
    if (x == 0 || y == 0 || x + 1 >= width || y + 1 >= height) {
        return true;
    }
    return mask[index - 1] == 0 || mask[index + 1] == 0 ||
           mask[index - width] == 0 || mask[index + width] == 0;
}

float body_selection_continuity(
    const Component2D& component,
    const std::array<std::size_t, 4>& previous) {
    const float previous_min_x = static_cast<float>(previous[0]);
    const float previous_min_y = static_cast<float>(previous[1]);
    const float previous_max_x = static_cast<float>(previous[2]);
    const float previous_max_y = static_cast<float>(previous[3]);
    const float current_min_x = static_cast<float>(component.min_x);
    const float current_min_y = static_cast<float>(component.min_y);
    const float current_max_x = static_cast<float>(component.max_x);
    const float current_max_y = static_cast<float>(component.max_y);

    const float intersection_width = std::max(
        0.0F, std::min(previous_max_x, current_max_x) -
                  std::max(previous_min_x, current_min_x) + 1.0F);
    const float intersection_height = std::max(
        0.0F, std::min(previous_max_y, current_max_y) -
                  std::max(previous_min_y, current_min_y) + 1.0F);
    const float intersection = intersection_width * intersection_height;
    const float previous_area =
        (previous_max_x - previous_min_x + 1.0F) *
        (previous_max_y - previous_min_y + 1.0F);
    const float current_area =
        (current_max_x - current_min_x + 1.0F) *
        (current_max_y - current_min_y + 1.0F);
    const float union_area = previous_area + current_area - intersection;
    const float iou = union_area > 0.0F ? intersection / union_area : 0.0F;

    const float previous_center_x = (previous_min_x + previous_max_x) * 0.5F;
    const float previous_center_y = (previous_min_y + previous_max_y) * 0.5F;
    const float current_center_x = (current_min_x + current_max_x) * 0.5F;
    const float current_center_y = (current_min_y + current_max_y) * 0.5F;
    const float center_distance = std::hypot(
        current_center_x - previous_center_x,
        current_center_y - previous_center_y);
    const float previous_diagonal = std::hypot(
        previous_max_x - previous_min_x + 1.0F,
        previous_max_y - previous_min_y + 1.0F);
    const float current_diagonal = std::hypot(
        current_max_x - current_min_x + 1.0F,
        current_max_y - current_min_y + 1.0F);
    const float maximum_distance = std::max(
        64.0F, std::max(previous_diagonal, current_diagonal) * 0.90F);
    const float distance_score = std::clamp(
        1.0F - center_distance / maximum_distance, 0.0F, 1.0F);
    return std::max(iou, distance_score * 0.75F);
}

const Component2D* select_body_component(
    const std::vector<Component2D>& components,
    std::size_t frame_width,
    std::size_t frame_height,
    const DepthAnchorConfig& config,
    const std::array<std::size_t, 4>* previous_bounds) {
    const double frame_area = static_cast<double>(frame_width) *
                              static_cast<double>(frame_height);
    const auto relative_min_area = static_cast<std::size_t>(
        std::ceil(frame_area * 0.015));
    const auto minimum_area = std::max(config.min_body_area, relative_min_area);

    const Component2D* best = nullptr;
    float best_score = 0.30F;
    for (const auto& component : components) {
        if (component.area < minimum_area ||
            component.touches_left || component.touches_right) {
            continue;
        }

        const float box_width =
            static_cast<float>(component.max_x - component.min_x + 1);
        const float box_height =
            static_cast<float>(component.max_y - component.min_y + 1);
        const float width_fraction = box_width / static_cast<float>(frame_width);
        const float height_fraction = box_height / static_cast<float>(frame_height);
        const float aspect = box_width / std::max(1.0F, box_height);
        const float fill = static_cast<float>(component.area) /
                           (box_width * box_height);

        // A person may be cropped by the top or bottom of the image. Only the
        // horizontal borders are rejected here; the floor-relative dimensions
        // decide whether the remaining 3D cluster is human-sized.
        if (width_fraction < 0.06F || height_fraction < 0.18F ||
            aspect < 0.12F || aspect > 2.40F ||
            fill < 0.025F || fill > 1.05F) {
            continue;
        }

        const float area_fraction = static_cast<float>(
            static_cast<double>(component.area) / frame_area);
        const float area_score = std::clamp(area_fraction / 0.11F, 0.0F, 1.0F);

        float score = 0.0F;
        if (component.floor_geometry_valid) {
            const float body_width = component.physical_width_mm;
            const float body_height = component.physical_height_mm;
            const float body_depth = component.physical_depth_mm;
            if (body_height < 800.0F || body_height > 2300.0F ||
                body_width < 180.0F || body_width > 1000.0F ||
                body_depth < 60.0F || body_depth > 1000.0F ||
                component.max_height_above_floor_mm < 650.0F) {
                continue;
            }

            const float height_score = std::clamp(
                1.0F - std::abs(body_height - 1650.0F) / 1000.0F,
                0.0F, 1.0F);
            const float width_score = std::clamp(
                1.0F - std::abs(body_width - 500.0F) / 700.0F,
                0.0F, 1.0F);
            const float depth_score = std::clamp(
                1.0F - std::abs(body_depth - 400.0F) / 800.0F,
                0.0F, 1.0F);
            const float proximity_score = std::clamp(
                1.0F - component.median_depth_mm / 4500.0F,
                0.0F, 1.0F);
            score = 0.35F * area_score + 0.23F * height_score +
                    0.18F * width_score + 0.12F * depth_score +
                    0.12F * proximity_score;
        } else {
            const float height_score = std::clamp(height_fraction / 0.65F, 0.0F, 1.0F);
            const float aspect_score = std::clamp(
                1.0F - std::abs(aspect - 0.65F) / 1.75F, 0.0F, 1.0F);
            const float fill_score = std::clamp((fill - 0.025F) / 0.55F, 0.0F, 1.0F);
            score = 0.45F * area_score + 0.25F * height_score +
                    0.15F * aspect_score + 0.15F * fill_score;
        }

        if (previous_bounds != nullptr) {
            const float continuity = body_selection_continuity(component, *previous_bounds);
            // Temporal continuity is a tie-breaker, not a hard identity lock:
            // a clearly better current-frame component must still be allowed
            // to replace a stale or fragmented previous silhouette.
            if (continuity >= 0.10F) {
                score += 0.18F * continuity;
            }
        }

        if (score > best_score) {
            best_score = score;
            best = &component;
        }
    }

    return best;
}

bool valid_config(const DepthAnchorConfig& config) noexcept {
    const auto valid_fraction = [](float value) {
        return std::isfinite(value) && value > 0.0F && value < 1.0F;
    };
    return config.min_body_area > 0 && config.min_head_pixels > 0 &&
           config.min_hand_pixels > 0 && config.max_hand_candidates > 0 &&
           config.max_hand_candidates <= 2 &&
           valid_fraction(config.head_top_fraction) &&
           valid_fraction(config.head_half_width_fraction) &&
           valid_fraction(config.head_exclusion_half_width_fraction) &&
           valid_fraction(config.hand_bottom_fraction) &&
           valid_fraction(config.hand_patch_radius_fraction) &&
           valid_fraction(config.hand_nms_radius_fraction) &&
           config.hand_patch_radius_fraction < 0.25F &&
           config.hand_nms_radius_fraction < 0.5F;
}

} // namespace

DepthAnchorDetector::DepthAnchorDetector(DepthAnchorConfig config)
    : config_(std::move(config)) {
    if (!valid_config(config_)) {
        throw std::invalid_argument("Invalid depth anchor detector configuration");
    }
}

DepthAnchorCandidates DepthAnchorDetector::detect(
    const DepthFrame& frame, const CameraIntrinsics& intrinsics) {
    if (!frame.valid()) {
        throw std::invalid_argument("Depth anchor detector received an invalid frame");
    }
    if (!valid_camera_intrinsics(intrinsics)) {
        throw std::invalid_argument("Depth anchor detector received invalid camera intrinsics");
    }
    if (frame.width < 8 || frame.height < 8) {
        throw std::invalid_argument("Depth frame is too small for anchor detection");
    }

    DepthAnchorCandidates output;
    const auto components = find_depth_components(
        frame, intrinsics, config_.segmentation, &scene_model_);
    output.scene_plane_count = scene_model_.planes.size();
    if (previous_frame_width_ != frame.width ||
        previous_frame_height_ != frame.height) {
        previous_body_bounds_.reset();
        body_selection_misses_ = 0;
        previous_frame_width_ = frame.width;
        previous_frame_height_ = frame.height;
    }

    constexpr std::size_t maximum_body_selection_misses = 3;
    const auto* selected_body = select_body_component(
        components, frame.width, frame.height, config_,
        previous_body_bounds_ ? &*previous_body_bounds_ : nullptr);
    if (selected_body == nullptr) {
        if (previous_body_bounds_) {
            ++body_selection_misses_;
            if (body_selection_misses_ >= maximum_body_selection_misses) {
                previous_body_bounds_.reset();
                body_selection_misses_ = 0;
            }
        }
        return output;
    }

    body_selection_misses_ = 0;

    const auto& base_body = *selected_body;
    std::vector<const Component2D*> silhouette_components{&base_body};

    // Re-attach nearby, depth-compatible components: an extended arm can be
    // disconnected from the torso by a depth discontinuity or a one-pixel gap.
    const float base_width = static_cast<float>(base_body.max_x - base_body.min_x + 1);
    const float base_height = static_cast<float>(base_body.max_y - base_body.min_y + 1);
    const float base_center_x = (static_cast<float>(base_body.min_x) +
                                 static_cast<float>(base_body.max_x)) * 0.5F;
    const float base_center_y = (static_cast<float>(base_body.min_y) +
                                 static_cast<float>(base_body.max_y)) * 0.5F;
    const float attach_margin_x = std::max(60.0F, base_width * 0.75F);
    const float attach_margin_y = std::max(60.0F, base_height * 0.40F);
    const std::size_t max_attached_area = std::max(
        config_.min_hand_pixels * 16U,
        static_cast<std::size_t>(static_cast<double>(base_body.area) * 0.75));

    std::size_t body_min_x = base_body.min_x;
    std::size_t body_max_x = base_body.max_x;
    std::size_t body_min_y = base_body.min_y;
    std::size_t body_max_y = base_body.max_y;
    output.body_area = base_body.area;
    output.body_bounds_valid = true;
    output.body_min_x_px = body_min_x;
    output.body_min_y_px = body_min_y;
    output.body_max_x_px = body_max_x;
    output.body_max_y_px = body_max_y;
    output.body_width_mm = base_body.physical_width_mm;
    output.body_height_mm = base_body.physical_height_mm;
    output.body_depth_mm = base_body.physical_depth_mm;
    output.floor_geometry_valid = base_body.floor_geometry_valid;

    for (const auto& component : components) {
        if (&component == &base_body || component.area > max_attached_area) {
            continue;
        }
        if (std::abs(component.center_x - base_center_x) > attach_margin_x ||
            std::abs(component.center_y - base_center_y) > attach_margin_y ||
            std::abs(component.median_depth_mm - base_body.median_depth_mm) > 800.0F) {
            continue;
        }

        silhouette_components.push_back(&component);
        output.body_area += component.area;
        body_min_x = std::min(body_min_x, component.min_x);
        body_max_x = std::max(body_max_x, component.max_x);
        body_min_y = std::min(body_min_y, component.min_y);
        body_max_y = std::max(body_max_y, component.max_y);
    }

    // Include re-attached arm/hand components in the visual person bounds.
    output.body_min_x_px = body_min_x;
    output.body_min_y_px = body_min_y;
    output.body_max_x_px = body_max_x;
    output.body_max_y_px = body_max_y;

    // Match the next frame against the visible union, not only the torso's
    // seed component: arms may be disconnected and re-attached each frame.
    previous_body_bounds_ = std::array<std::size_t, 4>{
        body_min_x, body_min_y, body_max_x, body_max_y
    };

    output.body_found = true;
    const std::size_t width = frame.width;
    const std::size_t height = frame.height;
    std::vector<std::uint8_t> body_mask(width * height, 0);
    for (const auto* component : silhouette_components) {
        for (const auto pixel_index : component->pixel_indices) {
            if (pixel_index < body_mask.size()) {
                body_mask[pixel_index] = 1;
            }
        }
    }

    const float body_width = static_cast<float>(body_max_x - body_min_x + 1);
    const float body_height = static_cast<float>(body_max_y - body_min_y + 1);
    // The head ROI must come from the main torso/head component. Detached,
    // raised arms may extend the union's bounds far above the actual head.
    const float body_center_x = base_center_x;
    const float head_top = static_cast<float>(base_body.min_y);
    const float head_bottom = head_top + base_height * config_.head_top_fraction;
    const float head_half_width = base_width * config_.head_half_width_fraction;

    // 1. Head: estimate the vertical width profile in the calibrated 3D
    // lateral/up axes. The head cap, neck narrowing and shoulder widening
    // separate the head from raised arms and the upper torso.
    std::vector<PixelSample> head_samples;
    float head_confidence = 0.0F;
    HeadProfileDiagnostics head_profile_diagnostics;
    if (const auto profile = detect_head_vertical_profile(
            frame, base_body, intrinsics, scene_model_, config_.min_head_pixels,
            &head_profile_diagnostics)) {
        output.head_profile_used = true;
        head_samples = profile->pixels;
        head_confidence = profile->confidence;
    } else {
        // Safe fallback for small synthetic frames, missing floor geometry,
        // unusual head shapes, or profiles with insufficient depth support.
        head_samples.reserve(config_.min_head_pixels * 4);
        for (const auto pixel_index : base_body.pixel_indices) {
            const auto x = pixel_index % width;
            const auto y = pixel_index / width;
            const float fx = static_cast<float>(x);
            const float fy = static_cast<float>(y);
            if (fy > head_bottom ||
                std::abs(fx - body_center_x) > head_half_width) {
                continue;
            }
            const auto depth = frame.depth_mm[pixel_index];
            if (depth < config_.segmentation.min_depth_mm ||
                depth > config_.segmentation.max_depth_mm) {
                continue;
            }
            head_samples.push_back(PixelSample{fx, fy, depth});
        }
        if (head_samples.size() >= config_.min_head_pixels) {
            const float support_score = std::min(
                1.0F, static_cast<float>(head_samples.size()) /
                          static_cast<float>(config_.min_head_pixels * 5));
            head_confidence = 0.25F + 0.45F * support_score;
        }
    }

    output.head_profile_stage = head_profile_diagnostics.stage;
    output.head_profile_neck_band = head_profile_diagnostics.neck_band;
    output.head_profile_shoulders_band = head_profile_diagnostics.shoulders_band;
    output.head_profile_cap_width_mm = head_profile_diagnostics.cap_width_mm;
    output.head_profile_cap_height_mm = head_profile_diagnostics.cap_height_mm;
    output.head_profile_pixels = head_profile_diagnostics.head_pixels;

    if (head_samples.size() >= config_.min_head_pixels) {
        output.head = make_candidate(head_samples, intrinsics, head_confidence);
    }

    // 3. Hands: inspect silhouette boundary from the top of the usable
    // body region down to the lower-body cutoff. Raised hands stay eligible.
    struct HandProposal {
        AnchorCandidate candidate;
        float score{};
    };
    std::vector<HandProposal> proposals;
    proposals.reserve(config_.max_hand_candidates);
    std::vector<PixelSample> patch;
    patch.reserve(128);
    const float body_top = head_top;
    const float torso_center_y = body_top + body_height * 0.50F;
    const float bottom_limit = body_top + body_height * config_.hand_bottom_fraction;
    const float head_exclusion = body_width * config_.head_exclusion_half_width_fraction;
    const float patch_radius = std::max(3.0F, body_height * config_.hand_patch_radius_fraction);
    const float nms_radius = std::max(6.0F, body_height * config_.hand_nms_radius_fraction);
    const float nms_radius_squared = nms_radius * nms_radius;
    const int radius = static_cast<int>(std::ceil(patch_radius));

    for (const auto* component : silhouette_components) {
      for (const auto pixel_index : component->pixel_indices) {
        const auto x = pixel_index % width;
        const auto y = pixel_index / width;
        if (!is_boundary_pixel(x, y, width, height, body_mask)) {
            continue;
        }

        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        if (fy > bottom_limit) {
            continue;
        }
        if (fy <= head_bottom && std::abs(fx - body_center_x) <= head_exclusion) {
            continue;
        }
        if (fy > head_bottom &&
            std::abs(fx - body_center_x) <= body_width * 0.12F) {
            continue;
        }

        const float normalized_x = (fx - body_center_x) /
                                   std::max(1.0F, body_width * 0.5F);
        const float normalized_y = (fy - torso_center_y) /
                                   std::max(1.0F, body_height * 0.5F);
        const float score = std::sqrt(normalized_x * normalized_x +
                                      normalized_y * normalized_y * 0.35F);
        if (score < 0.35F) {
            continue;
        }

        std::size_t nearby_index = proposals.size();
        bool dominated = false;
        for (std::size_t i = 0; i < proposals.size(); ++i) {
            const float dx = fx - proposals[i].candidate.center_x_px;
            const float dy = fy - proposals[i].candidate.center_y_px;
            if (dx * dx + dy * dy < nms_radius_squared) {
                nearby_index = i;
                dominated = score <= proposals[i].score;
                break;
            }
        }
        if (dominated) {
            continue;
        }

        const int x0 = std::max(0, static_cast<int>(x) - radius);
        const int y0 = std::max(0, static_cast<int>(y) - radius);
        const int x1 = std::min(static_cast<int>(width) - 1, static_cast<int>(x) + radius);
        const int y1 = std::min(static_cast<int>(height) - 1, static_cast<int>(y) + radius);

        patch.clear();
        for (int py = y0; py <= y1; ++py) {
            for (int px = x0; px <= x1; ++px) {
                const float dx = static_cast<float>(px) - fx;
                const float dy = static_cast<float>(py) - fy;
                if (dx * dx + dy * dy > patch_radius * patch_radius) {
                    continue;
                }
                const auto patch_index = static_cast<std::size_t>(py) * width +
                                         static_cast<std::size_t>(px);
                if (body_mask[patch_index] == 0) {
                    continue;
                }
                const auto depth = frame.depth_mm[patch_index];
                if (depth < config_.segmentation.min_depth_mm ||
                    depth > config_.segmentation.max_depth_mm) {
                    continue;
                }
                patch.push_back(PixelSample{
                    static_cast<float>(px), static_cast<float>(py), depth
                });
            }
        }

        if (patch.size() < config_.min_hand_pixels) {
            continue;
        }

        const float support = std::min(
            1.0F, static_cast<float>(patch.size()) /
                      static_cast<float>(config_.min_hand_pixels * 4));
        const float confidence = 0.20F + 0.30F * support +
                                 0.25F * std::clamp(score, 0.0F, 1.0F);
        HandProposal proposal{make_candidate(patch, intrinsics, confidence), score};
        if (nearby_index < proposals.size()) {
            proposals[nearby_index] = std::move(proposal);
        } else {
            proposals.push_back(std::move(proposal));
        }
      }
    }

    std::sort(proposals.begin(), proposals.end(),
        [](const HandProposal& left, const HandProposal& right) {
            return left.score > right.score;
        });

    for (const auto& proposal : proposals) {
        const bool overlaps_existing = std::any_of(
            output.hands.begin(), output.hands.end(),
            [&proposal, nms_radius](const AnchorCandidate& existing) {
                const float dx = proposal.candidate.center_x_px - existing.center_x_px;
                const float dy = proposal.candidate.center_y_px - existing.center_y_px;
                return dx * dx + dy * dy < nms_radius * nms_radius;
            });
        if (overlaps_existing) {
            continue;
        }
        output.hands.push_back(proposal.candidate);
        if (output.hands.size() >= config_.max_hand_candidates) {
            break;
        }
    }

    return output;
}

} // namespace driver4vr
