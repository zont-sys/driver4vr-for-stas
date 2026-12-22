#include "driver4vr/depth_processing.hpp"

#include "driver4vr/camera_calibration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace driver4vr {
namespace {

struct SampledPoint {
    float x_mm{};
    float y_mm{};
    float z_mm{};
    std::size_t pixel_x{};
    std::size_t pixel_y{};
    std::size_t grid_x{};
    std::size_t grid_y{};
    std::uint16_t depth_mm{};
};

struct PlaneFit {
    DepthPlane plane{};
    std::size_t inliers{};
    bool valid{false};
};

float dot(const Point3f& a, const Point3f& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Point3f subtract(const Point3f& a, const Point3f& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Point3f cross(const Point3f& a, const Point3f& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float squared_length(const Point3f& value) noexcept {
    return dot(value, value);
}

float length(const Point3f& value) noexcept {
    return std::sqrt(squared_length(value));
}

Point3f normalized(const Point3f& value) noexcept {
    const float magnitude = length(value);
    if (!(magnitude > 1e-6F)) {
        return {};
    }
    return {value.x / magnitude, value.y / magnitude, value.z / magnitude};
}

float plane_distance(const DepthPlane& plane, const SampledPoint& point) noexcept {
    return plane.normal.x * point.x_mm +
           plane.normal.y * point.y_mm +
           plane.normal.z * point.z_mm + plane.offset_mm;
}

Point3f to_camera_mm(
    std::size_t x,
    std::size_t y,
    std::uint16_t depth,
    const CameraIntrinsics& intrinsics) noexcept {
    const float z = static_cast<float>(depth);
    return {
        (static_cast<float>(x) - intrinsics.cx) * z / intrinsics.fx,
        (static_cast<float>(y) - intrinsics.cy) * z / intrinsics.fy,
        z
    };
}

std::vector<Component2D> find_depth_components_2d(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    const SegmentationConfig& config) {
    const auto width = frame.width;
    const auto height = frame.height;
    std::vector<std::uint8_t> visited(width * height, 0);
    std::vector<std::size_t> queue;
    std::vector<std::uint16_t> depths;
    std::vector<Component2D> result;
    queue.reserve(2048);
    depths.reserve(2048);

    constexpr int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    constexpr int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const auto start = y * width + x;
            const auto start_depth = frame.depth_mm[start];
            if (visited[start] || start_depth < config.min_depth_mm ||
                start_depth > config.max_depth_mm) {
                continue;
            }

            visited[start] = 1;
            queue.clear();
            depths.clear();
            queue.push_back(start);

            std::size_t min_x = x, max_x = x, min_y = y, max_y = y;
            std::uint16_t component_min_depth = start_depth;
            std::uint16_t component_max_depth = start_depth;
            double sum_x = 0.0, sum_y = 0.0;

            for (std::size_t head = 0; head < queue.size(); ++head) {
                const auto index = queue[head];
                const auto px = index % width;
                const auto py = index / width;
                const auto value = frame.depth_mm[index];
                sum_x += static_cast<double>(px);
                sum_y += static_cast<double>(py);
                depths.push_back(value);
                min_x = std::min(min_x, px);
                max_x = std::max(max_x, px);
                min_y = std::min(min_y, py);
                max_y = std::max(max_y, py);

                for (int k = 0; k < 8; ++k) {
                    const auto nx = static_cast<long long>(px) + dx[k];
                    const auto ny = static_cast<long long>(py) + dy[k];
                    if (nx < 0 || ny < 0 ||
                        nx >= static_cast<long long>(width) ||
                        ny >= static_cast<long long>(height)) {
                        continue;
                    }
                    const auto ni = static_cast<std::size_t>(ny) * width +
                                    static_cast<std::size_t>(nx);
                    if (visited[ni]) {
                        continue;
                    }
                    const auto nd = frame.depth_mm[ni];
                    if (nd < config.min_depth_mm || nd > config.max_depth_mm ||
                        std::abs(static_cast<int>(nd) - static_cast<int>(value)) > 120) {
                        continue;
                    }
                    const auto next_min_depth = std::min(component_min_depth, nd);
                    const auto next_max_depth = std::max(component_max_depth, nd);
                    if (static_cast<unsigned int>(next_max_depth - next_min_depth) >
                        config.max_component_depth_span_mm) {
                        continue;
                    }
                    visited[ni] = 1;
                    queue.push_back(ni);
                    component_min_depth = next_min_depth;
                    component_max_depth = next_max_depth;
                }
            }

            const auto area = queue.size();
            if (area < config.min_area || area > config.max_area) {
                continue;
            }

            const auto middle = depths.begin() +
                                static_cast<std::ptrdiff_t>(depths.size() / 2);
            std::nth_element(depths.begin(), middle, depths.end());
            const float z_m = static_cast<float>(*middle) / 1000.0F;
            const float cx = static_cast<float>(sum_x / static_cast<double>(area));
            const float cy = static_cast<float>(sum_y / static_cast<double>(area));

            Component2D component;
            component.area = area;
            component.min_x = min_x;
            component.min_y = min_y;
            component.max_x = max_x;
            component.max_y = max_y;
            component.center_x = cx;
            component.center_y = cy;
            component.median_depth_mm = static_cast<float>(*middle);
            component.center_3d_m = {
                (cx - intrinsics.cx) * z_m / intrinsics.fx,
                (cy - intrinsics.cy) * z_m / intrinsics.fy,
                z_m
            };
            component.physical_width_mm =
                (static_cast<float>(max_x - min_x + 1) * z_m * 1000.0F) /
                intrinsics.fx;
            component.physical_height_mm =
                (static_cast<float>(max_y - min_y + 1) * z_m * 1000.0F) /
                intrinsics.fy;
            component.physical_depth_mm =
                static_cast<float>(component_max_depth - component_min_depth);
            component.touches_left = min_x == 0;
            component.touches_right = max_x + 1 >= width;
            component.pixel_indices = queue;
            result.push_back(std::move(component));
        }
    }

    std::sort(result.begin(), result.end(),
        [](const auto& a, const auto& b) { return a.area > b.area; });
    return result;
}

PlaneFit fit_dominant_plane(
    const std::vector<SampledPoint>& points,
    const std::vector<std::size_t>& candidates,
    const Point3f* up_normal,
    std::size_t iterations,
    float inlier_tolerance_mm,
    std::size_t minimum_inliers,
    std::uint32_t seed) {
    PlaneFit best;
    if (candidates.size() < 3) {
        return best;
    }

    std::mt19937 random(seed);
    std::uniform_int_distribution<std::size_t> pick(0, candidates.size() - 1);

    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        const auto ia = candidates[pick(random)];
        const auto ib = candidates[pick(random)];
        const auto ic = candidates[pick(random)];
        if (ia == ib || ia == ic || ib == ic) {
            continue;
        }

        const auto& a = points[ia];
        const auto& b = points[ib];
        const auto& c = points[ic];
        const Point3f pa{a.x_mm, a.y_mm, a.z_mm};
        const Point3f pb{b.x_mm, b.y_mm, b.z_mm};
        const Point3f pc{c.x_mm, c.y_mm, c.z_mm};
        constexpr float minimum_sample_separation_squared = 250.0F * 250.0F;
        if (squared_length(subtract(pa, pb)) < minimum_sample_separation_squared ||
            squared_length(subtract(pa, pc)) < minimum_sample_separation_squared ||
            squared_length(subtract(pb, pc)) < minimum_sample_separation_squared) {
            continue;
        }

        const Point3f raw_normal = cross(subtract(pb, pa), subtract(pc, pa));
        Point3f normal = normalized(raw_normal);
        if (length(normal) < 0.5F) {
            continue;
        }

        if (up_normal == nullptr) {
            // Kinect camera coordinates have +Y pointing down. A floor normal
            // therefore points mostly towards -Y.
            if (std::abs(normal.y) < 0.65F) {
                continue;
            }
            if (normal.y > 0.0F) {
                normal = {-normal.x, -normal.y, -normal.z};
            }
        } else if (std::abs(dot(normal, *up_normal)) > 0.25F) {
            // A wall's normal is approximately perpendicular to the floor normal.
            continue;
        }

        DepthPlane plane{
            normal,
            -dot(normal, pa)
        };

        std::size_t inliers = 0;
        for (const auto candidate_index : candidates) {
            if (std::abs(plane_distance(plane, points[candidate_index])) <=
                inlier_tolerance_mm) {
                ++inliers;
            }
        }

        if (inliers > best.inliers) {
            best.plane = plane;
            best.inliers = inliers;
            best.valid = true;
        }
    }

    if (!best.valid || best.inliers < minimum_inliers) {
        return {};
    }
    return best;
}

std::size_t count_plane_support(
    const DepthPlane& plane,
    const std::vector<SampledPoint>& points,
    float tolerance_mm) {
    return static_cast<std::size_t>(std::count_if(
        points.begin(), points.end(),
        [&plane, tolerance_mm](const SampledPoint& point) {
            return std::abs(plane_distance(plane, point)) <= tolerance_mm;
        }));
}

bool is_plausible_wall(
    const DepthPlane& plane,
    const std::vector<SampledPoint>& points,
    const std::vector<std::size_t>& candidates,
    const Point3f& up_normal) {
    constexpr float cell_size_mm = 100.0F;
    const Point3f side = normalized(cross(up_normal, plane.normal));
    if (length(side) < 0.5F) {
        return false;
    }

    float min_side = std::numeric_limits<float>::max();
    float max_side = -std::numeric_limits<float>::max();
    float min_height = std::numeric_limits<float>::max();
    float max_height = -std::numeric_limits<float>::max();
    std::vector<std::pair<float, float>> inlier_positions;
    inlier_positions.reserve(candidates.size() / 4);

    for (const auto index : candidates) {
        const auto& point = points[index];
        if (std::abs(plane_distance(plane, point)) > 45.0F) {
            continue;
        }
        const Point3f position{point.x_mm, point.y_mm, point.z_mm};
        const float side_position = dot(side, position);
        const float height_position = dot(up_normal, position);
        min_side = std::min(min_side, side_position);
        max_side = std::max(max_side, side_position);
        min_height = std::min(min_height, height_position);
        max_height = std::max(max_height, height_position);
        inlier_positions.emplace_back(side_position, height_position);
    }

    const float wall_width = max_side - min_side;
    const float wall_height = max_height - min_height;
    if (wall_width < 1500.0F || wall_height < 800.0F ||
        inlier_positions.size() < 150) {
        return false;
    }

    const auto cells_wide = static_cast<std::size_t>(
        std::floor(wall_width / cell_size_mm) + 1.0F);
    const auto cells_high = static_cast<std::size_t>(
        std::floor(wall_height / cell_size_mm) + 1.0F);
    if (cells_wide == 0 || cells_high == 0 ||
        cells_wide > 1000 || cells_high > 1000) {
        return false;
    }

    std::vector<std::uint8_t> occupied(cells_wide * cells_high, 0);
    std::size_t used_cells = 0;
    for (const auto& position : inlier_positions) {
        const auto x = std::min(
            cells_wide - 1,
            static_cast<std::size_t>((position.first - min_side) / cell_size_mm));
        const auto y = std::min(
            cells_high - 1,
            static_cast<std::size_t>((position.second - min_height) / cell_size_mm));
        auto& cell = occupied[y * cells_wide + x];
        if (cell == 0) {
            cell = 1;
            ++used_cells;
        }
    }

    const float coverage = static_cast<float>(used_cells) /
                           static_cast<float>(cells_wide * cells_high);
    return coverage >= 0.45F;
}

bool same_camera_intrinsics(
    const CameraIntrinsics& lhs,
    const CameraIntrinsics& rhs) noexcept {
    constexpr float tolerance = 1e-3F;
    return std::abs(lhs.fx - rhs.fx) <= tolerance &&
           std::abs(lhs.fy - rhs.fy) <= tolerance &&
           std::abs(lhs.cx - rhs.cx) <= tolerance &&
           std::abs(lhs.cy - rhs.cy) <= tolerance;
}

void estimate_scene_planes(
    const std::vector<SampledPoint>& points,
    std::size_t frame_width,
    std::size_t frame_height,
    const CameraIntrinsics& intrinsics,
    DepthSceneModel& model) {
    model.planes.clear();
    model.floor_valid = false;
    model.up_normal = {};
    model.frame_width = frame_width;
    model.frame_height = frame_height;
    model.intrinsics = intrinsics;
    model.intrinsics_valid = true;
    model.frames_since_update = 0;

    std::vector<std::size_t> lower_image_points;
    lower_image_points.reserve(points.size() / 2);
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (points[i].pixel_y >= static_cast<std::size_t>(
                static_cast<float>(frame_height) * 0.42F)) {
            lower_image_points.push_back(i);
        }
    }

    const auto floor = fit_dominant_plane(
        points, lower_image_points, nullptr,
        320, 45.0F, 300, 0x4b1dU);
    if (!floor.valid) {
        return;
    }

    model.planes.push_back(floor.plane);
    model.up_normal = floor.plane.normal;
    model.floor_valid = true;

    std::vector<std::size_t> remaining;
    remaining.reserve(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (std::abs(plane_distance(floor.plane, points[i])) > 45.0F) {
            remaining.push_back(i);
        }
    }

    const auto minimum_wall_support = std::max<std::size_t>(
        250, points.size() / 28);
    constexpr int maximum_wall_fit_attempts = 3;
    std::size_t accepted_walls = 0;
    for (int attempt = 0;
         attempt < maximum_wall_fit_attempts &&
         accepted_walls < 2 &&
         remaining.size() >= minimum_wall_support;
         ++attempt) {
        const auto fit = fit_dominant_plane(
            points, remaining, &model.up_normal,
            320, 45.0F, minimum_wall_support,
            static_cast<std::uint32_t>(0x91e1U) +
                static_cast<std::uint32_t>(attempt) * 7919U);
        if (!fit.valid) {
            break;
        }

        const bool plausible =
            is_plausible_wall(fit.plane, points, remaining, model.up_normal);
        const auto previous_size = remaining.size();
        remaining.erase(
            std::remove_if(remaining.begin(), remaining.end(),
                [&points, &fit](std::size_t index) {
                    return std::abs(plane_distance(fit.plane, points[index])) <= 45.0F;
                }),
            remaining.end());
        if (remaining.size() == previous_size) {
            break;
        }

        if (plausible) {
            model.planes.push_back(fit.plane);
            ++accepted_walls;
        }
    }
}

bool cached_scene_model_is_valid(
    const DepthSceneModel& model,
    const std::vector<SampledPoint>& points) {
    if (!model.floor_valid || model.planes.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < model.planes.size(); ++i) {
        const auto support = count_plane_support(model.planes[i], points, 55.0F);
        const auto minimum = i == 0
            ? std::max<std::size_t>(150, points.size() / 100)
            : std::max<std::size_t>(100, points.size() / 160);
        if (support < minimum) {
            return false;
        }
    }
    return true;
}

Point3f camera_axis_depth(const Point3f& lateral, const Point3f& up) noexcept {
    return normalized(cross(lateral, up));
}

std::vector<Component2D> find_depth_components_3d(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    const SegmentationConfig& config,
    DepthSceneModel& scene_model) {
    constexpr std::size_t sample_step = 4;
    constexpr std::size_t scene_model_refresh_interval_frames = 9;
    constexpr int neighbour_reach = 2;
    constexpr float base_join_mm = 70.0F;
    constexpr float depth_growth_mm = 6.0F;
    constexpr float plane_tolerance_mm = 45.0F;
    constexpr int sample_support_tolerance_mm = 100;
    constexpr int consensus_span_mm = 40;
    const auto valid_depth = [&](std::uint16_t depth) {
        return depth >= config.min_depth_mm && depth <= config.max_depth_mm;
    };

    const std::size_t grid_width =
        (frame.width + sample_step - 1) / sample_step;
    const std::size_t grid_height =
        (frame.height + sample_step - 1) / sample_step;
    std::vector<SampledPoint> points;
    points.reserve(grid_width * grid_height);

    std::vector<int> grid(grid_width * grid_height, -1);
    for (std::size_t gy = 0; gy < grid_height; ++gy) {
        for (std::size_t gx = 0; gx < grid_width; ++gx) {
            const std::size_t start_x = gx * sample_step;
            const std::size_t start_y = gy * sample_step;
            const std::size_t end_x = std::min(frame.width, start_x + sample_step);
            const std::size_t end_y = std::min(frame.height, start_y + sample_step);
            std::size_t x = std::min(frame.width - 1, start_x + sample_step / 2);
            const std::size_t y = std::min(frame.height - 1, start_y + sample_step / 2);
            auto depth = frame.depth_mm[y * frame.width + x];
            if (config.robust_3d_sampling && x > start_x && y > start_y &&
                x + 1 < end_x && y + 1 < end_y) {
                const std::array peers{
                    frame.depth_mm[y * frame.width + x - 1],
                    frame.depth_mm[y * frame.width + x + 1],
                    frame.depth_mm[(y - 1) * frame.width + x],
                    frame.depth_mm[(y + 1) * frame.width + x]
                };
                const auto [low, high] = std::minmax_element(peers.begin(), peers.end());
                if (valid_depth(*low) && valid_depth(*high) &&
                    static_cast<int>(*high) - *low <= consensus_span_mm &&
                    (!valid_depth(depth) ||
                     static_cast<int>(depth) < static_cast<int>(*low) - sample_support_tolerance_mm ||
                     static_cast<int>(depth) > static_cast<int>(*high) + sample_support_tolerance_mm)) {
                    // Re-seed with an actual neighbour, not an interpolated depth.
                    --x;
                    depth = peers.front();
                }
            }
            if (!valid_depth(depth)) {
                continue;
            }
            const auto position = to_camera_mm(x, y, depth, intrinsics);
            const auto point_index = static_cast<int>(points.size());
            grid[gy * grid_width + gx] = point_index;
            points.push_back(SampledPoint{
                position.x, position.y, position.z,
                x, y, gx, gy, depth
            });
        }
    }
    if (points.size() < 600) {
        if (scene_model.frames_since_update < scene_model_refresh_interval_frames) {
            ++scene_model.frames_since_update;
        }
        return find_depth_components_2d(frame, intrinsics, config);
    }

    const bool dimensions_changed =
        scene_model.frame_width != frame.width ||
        scene_model.frame_height != frame.height;
    const bool intrinsics_changed =
        !scene_model.intrinsics_valid ||
        !same_camera_intrinsics(scene_model.intrinsics, intrinsics);
    const bool refresh_due =
        dimensions_changed || intrinsics_changed || !scene_model.floor_valid ||
        scene_model.frames_since_update >= scene_model_refresh_interval_frames;
    if (refresh_due || !cached_scene_model_is_valid(scene_model, points)) {
        estimate_scene_planes(points, frame.width, frame.height, intrinsics, scene_model);
    }
    ++scene_model.frames_since_update;

    if (!scene_model.floor_valid) {
        return find_depth_components_2d(frame, intrinsics, config);
    }

    std::vector<std::uint8_t> removed(points.size(), 0);
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (const auto& plane : scene_model.planes) {
            if (std::abs(plane_distance(plane, points[i])) <= plane_tolerance_mm) {
                removed[i] = 1;
                break;
            }
        }
        if (!removed[i]) {
            grid[points[i].grid_y * grid_width + points[i].grid_x] =
                static_cast<int>(i);
        } else {
            grid[points[i].grid_y * grid_width + points[i].grid_x] = -1;
        }
    }

    std::vector<std::uint8_t> visited(grid.size(), 0);
    std::vector<std::size_t> queue;
    queue.reserve(4096);
    std::vector<std::uint16_t> depths;
    depths.reserve(4096);
    std::vector<Component2D> result;

    Point3f lateral = normalized(cross(scene_model.up_normal, Point3f{0.0F, 0.0F, 1.0F}));
    if (length(lateral) < 0.5F) {
        lateral = {1.0F, 0.0F, 0.0F};
    }
    const Point3f vertical = scene_model.up_normal;
    const Point3f forward = camera_axis_depth(lateral, vertical);

    for (std::size_t gy = 0; gy < grid_height; ++gy) {
        for (std::size_t gx = 0; gx < grid_width; ++gx) {
            const auto start_cell = gy * grid_width + gx;
            if (visited[start_cell] || grid[start_cell] < 0) {
                continue;
            }

            visited[start_cell] = 1;
            queue.clear();
            depths.clear();
            queue.push_back(static_cast<std::size_t>(grid[start_cell]));
            double sum_x_mm = 0.0, sum_y_mm = 0.0, sum_z_mm = 0.0;

            float min_lateral = std::numeric_limits<float>::max();
            float max_lateral = -std::numeric_limits<float>::max();
            float min_vertical = std::numeric_limits<float>::max();
            float max_vertical = -std::numeric_limits<float>::max();
            float min_forward = std::numeric_limits<float>::max();
            float max_forward = -std::numeric_limits<float>::max();

            for (std::size_t head = 0; head < queue.size(); ++head) {
                const auto point_index = queue[head];
                const auto& point = points[point_index];
                const Point3f p{point.x_mm, point.y_mm, point.z_mm};
                sum_x_mm += point.x_mm;
                sum_y_mm += point.y_mm;
                sum_z_mm += point.z_mm;
                depths.push_back(point.depth_mm);

                const float along_lateral = dot(lateral, p);
                const float above_floor = dot(vertical, p) + scene_model.planes.front().offset_mm;
                const float along_forward = dot(forward, p);
                min_lateral = std::min(min_lateral, along_lateral);
                max_lateral = std::max(max_lateral, along_lateral);
                min_vertical = std::min(min_vertical, above_floor);
                max_vertical = std::max(max_vertical, above_floor);
                min_forward = std::min(min_forward, along_forward);
                max_forward = std::max(max_forward, along_forward);

                for (int offset_y = -neighbour_reach;
                     offset_y <= neighbour_reach; ++offset_y) {
                    for (int offset_x = -neighbour_reach;
                         offset_x <= neighbour_reach; ++offset_x) {
                        if (offset_x == 0 && offset_y == 0) {
                            continue;
                        }
                        const auto next_x = static_cast<long long>(point.grid_x) + offset_x;
                        const auto next_y = static_cast<long long>(point.grid_y) + offset_y;
                        if (next_x < 0 || next_y < 0 ||
                            next_x >= static_cast<long long>(grid_width) ||
                            next_y >= static_cast<long long>(grid_height)) {
                            continue;
                        }
                        const auto next_cell = static_cast<std::size_t>(next_y) *
                                                   grid_width +
                                               static_cast<std::size_t>(next_x);
                        if (visited[next_cell] || grid[next_cell] < 0) {
                            continue;
                        }
                        const auto next_index =
                            static_cast<std::size_t>(grid[next_cell]);
                        const auto& next = points[next_index];
                        const float average_depth_m =
                            (point.z_mm + next.z_mm) * 0.0005F;
                        const float join_limit =
                            base_join_mm + depth_growth_mm *
                                               average_depth_m * average_depth_m;
                        const float dx = point.x_mm - next.x_mm;
                        const float dy = point.y_mm - next.y_mm;
                        const float dz = point.z_mm - next.z_mm;
                        const float distance_squared = dx * dx + dy * dy + dz * dz;
                        if (distance_squared > join_limit * join_limit) {
                            continue;
                        }
                        visited[next_cell] = 1;
                        queue.push_back(next_index);
                    }
                }
            }

            const auto sample_count = queue.size();
            const auto min_sample_count = std::max<std::size_t>(
                10, (config.min_area + sample_step * sample_step - 1) /
                        (sample_step * sample_step));
            if (sample_count < min_sample_count) {
                continue;
            }

            const auto middle = depths.begin() +
                                static_cast<std::ptrdiff_t>(depths.size() / 2);
            std::nth_element(depths.begin(), middle, depths.end());

            Component2D component;
            component.median_depth_mm = static_cast<float>(*middle);
            component.center_3d_m = {
                static_cast<float>(sum_x_mm / static_cast<double>(sample_count) / 1000.0),
                static_cast<float>(sum_y_mm / static_cast<double>(sample_count) / 1000.0),
                static_cast<float>(sum_z_mm / static_cast<double>(sample_count) / 1000.0)
            };
            component.physical_width_mm = max_lateral - min_lateral;
            component.physical_height_mm = max_vertical - min_vertical;
            component.physical_depth_mm = max_forward - min_forward;
            component.min_height_above_floor_mm = min_vertical;
            component.max_height_above_floor_mm = max_vertical;
            component.floor_geometry_valid = true;
            component.min_x = frame.width - 1;
            component.min_y = frame.height - 1;
            component.max_x = 0;
            component.max_y = 0;
            component.pixel_indices.reserve(sample_count * sample_step * sample_step);

            for (const auto sample_index : queue) {
                const auto& sample = points[sample_index];
                const auto start_x = sample.grid_x * sample_step;
                const auto start_y = sample.grid_y * sample_step;
                const auto end_x = std::min(frame.width, start_x + sample_step);
                const auto end_y = std::min(frame.height, start_y + sample_step);
                const Point3f sample_position{
                    sample.x_mm, sample.y_mm, sample.z_mm
                };
                const float average_depth_m = sample.z_mm * 0.001F;
                const float pixel_support_radius =
                    std::max(65.0F, base_join_mm +
                                       depth_growth_mm * average_depth_m * average_depth_m);

                for (std::size_t py = start_y; py < end_y; ++py) {
                    for (std::size_t px = start_x; px < end_x; ++px) {
                        const auto pixel_index = py * frame.width + px;
                        const auto depth = frame.depth_mm[pixel_index];
                        if (depth < config.min_depth_mm || depth > config.max_depth_mm ||
                            std::abs(static_cast<int>(depth) -
                                     static_cast<int>(sample.depth_mm)) > sample_support_tolerance_mm) {
                            continue;
                        }

                        const auto pixel_position =
                            to_camera_mm(px, py, depth, intrinsics);
                        const auto delta = subtract(pixel_position, sample_position);
                        if (squared_length(delta) >
                            pixel_support_radius * pixel_support_radius) {
                            continue;
                        }
                        bool lies_on_room_plane = false;
                        for (const auto& plane : scene_model.planes) {
                            if (std::abs(dot(plane.normal, pixel_position) +
                                         plane.offset_mm) <= plane_tolerance_mm) {
                                lies_on_room_plane = true;
                                break;
                            }
                        }
                        if (lies_on_room_plane) {
                            continue;
                        }

                        component.pixel_indices.push_back(pixel_index);
                        component.min_x = std::min(component.min_x, px);
                        component.max_x = std::max(component.max_x, px);
                        component.min_y = std::min(component.min_y, py);
                        component.max_y = std::max(component.max_y, py);
                    }
                }
            }

            if (component.pixel_indices.empty()) {
                continue;
            }

            component.area = component.pixel_indices.size();
            component.touches_left = component.min_x == 0;
            component.touches_right = component.max_x + 1 >= frame.width;
            double pixel_sum_x = 0.0;
            double pixel_sum_y = 0.0;
            for (const auto pixel_index : component.pixel_indices) {
                pixel_sum_x += static_cast<double>(pixel_index % frame.width);
                pixel_sum_y += static_cast<double>(pixel_index / frame.width);
            }
            component.center_x = static_cast<float>(
                pixel_sum_x / static_cast<double>(component.area));
            component.center_y = static_cast<float>(
                pixel_sum_y / static_cast<double>(component.area));
            if (component.area >= config.min_area &&
                component.area <= config.max_area) {
                result.push_back(std::move(component));
            }
        }
    }

    std::sort(result.begin(), result.end(),
        [](const auto& a, const auto& b) { return a.area > b.area; });
    return result;
}

} // namespace

std::vector<Component2D> find_depth_components(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    const SegmentationConfig& config,
    DepthSceneModel* scene_model) {
    if (!frame.valid()) {
        throw std::invalid_argument("DepthFrame dimensions/storage mismatch");
    }
    if (!valid_camera_intrinsics(intrinsics)) {
        throw std::invalid_argument(
            "Camera intrinsics are invalid for a 640x480 Kinect depth image");
    }
    if (config.min_depth_mm == 0 || config.max_depth_mm <= config.min_depth_mm ||
        config.min_area == 0 || config.max_area < config.min_area ||
        config.max_component_depth_span_mm == 0) {
        throw std::invalid_argument("Invalid segmentation configuration");
    }

    // Tiny frames are used by unit tests and non-Kinect adapters. The full
    // Kinect path uses 3D scene planes and metric clustering instead.
    if (frame.width < 320 || frame.height < 240) {
        return find_depth_components_2d(frame, intrinsics, config);
    }

    DepthSceneModel local_model;
    auto& model = scene_model != nullptr ? *scene_model : local_model;
    return find_depth_components_3d(frame, intrinsics, config, model);
}

} // namespace driver4vr
