#include "driver4vr/depth_processing.hpp"
#include "driver4vr/camera_calibration.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
namespace driver4vr {
std::vector<Component2D> find_depth_components(
    const DepthFrame& frame, const CameraIntrinsics& intrinsics, const SegmentationConfig& config) {
    if (!frame.valid()) throw std::invalid_argument("DepthFrame dimensions/storage mismatch");
    if (!valid_camera_intrinsics(intrinsics))
        throw std::invalid_argument("Camera intrinsics are invalid for a 640x480 Kinect depth image");
    if (config.min_depth_mm == 0 || config.max_depth_mm <= config.min_depth_mm ||
        config.min_area == 0 || config.max_area < config.min_area ||
        config.max_component_depth_span_mm == 0)
        throw std::invalid_argument("Invalid segmentation configuration");

    const auto width = frame.width, height = frame.height;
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
            if (visited[start] || start_depth < config.min_depth_mm || start_depth > config.max_depth_mm) continue;
            visited[start] = 1;
            queue.clear();
            depths.clear();
            queue.push_back(start);
            std::size_t min_x=x, max_x=x, min_y=y, max_y=y;
            std::uint16_t component_min_depth = start_depth;
            std::uint16_t component_max_depth = start_depth;
            double sum_x=0.0, sum_y=0.0;
            for (std::size_t head=0; head<queue.size(); ++head) {
                const auto index=queue[head], px=index%width, py=index/width;
                const auto value=frame.depth_mm[index];
                sum_x += static_cast<double>(px); sum_y += static_cast<double>(py);
                depths.push_back(value);
                min_x=std::min(min_x,px); max_x=std::max(max_x,px);
                min_y=std::min(min_y,py); max_y=std::max(max_y,py);
                for (int k=0;k<8;++k) {
                    const auto nx=static_cast<long long>(px)+dx[k];
                    const auto ny=static_cast<long long>(py)+dy[k];
                    if (nx<0 || ny<0 || nx>=static_cast<long long>(width) || ny>=static_cast<long long>(height)) continue;
                    const auto ni=static_cast<std::size_t>(ny)*width+static_cast<std::size_t>(nx);
                    if (visited[ni]) continue;
                    const auto nd=frame.depth_mm[ni];
                    if (nd<config.min_depth_mm || nd>config.max_depth_mm ||
                        std::abs(static_cast<int>(nd)-static_cast<int>(value))>120) continue;
                    const auto next_min_depth = std::min(component_min_depth, nd);
                    const auto next_max_depth = std::max(component_max_depth, nd);
                    if (static_cast<unsigned int>(next_max_depth - next_min_depth) >
                        config.max_component_depth_span_mm) continue;
                    visited[ni]=1; queue.push_back(ni);
                    component_min_depth = next_min_depth;
                    component_max_depth = next_max_depth;
                }
            }
            const auto area=queue.size();
            if (area<config.min_area || area>config.max_area) continue;
            const auto middle=depths.begin()+static_cast<std::ptrdiff_t>(depths.size()/2);
            std::nth_element(depths.begin(),middle,depths.end());
            const float z=static_cast<float>(*middle)/1000.0F;
            const float cx=static_cast<float>(sum_x/static_cast<double>(area));
            const float cy=static_cast<float>(sum_y/static_cast<double>(area));
            Component2D component{
                area, min_x, min_y, max_x, max_y, cx, cy, static_cast<float>(*middle),
                Point3f{(cx-intrinsics.cx)*z/intrinsics.fx,
                        (cy-intrinsics.cy)*z/intrinsics.fy,z},
                queue
            };
            result.push_back(std::move(component));
        }
    }
    std::sort(result.begin(),result.end(),[](const auto& a,const auto& b){ return a.area>b.area; });
    return result;
}
} // namespace driver4vr
