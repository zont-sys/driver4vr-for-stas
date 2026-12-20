#include "HumanoidDetector.h"
#include "CudaAccel.h"
#include "Trace.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>

namespace {
    const float PI = 3.14159265358979323846f;
    const float TRIM = 0.015f;

    float DegreesToRadians(float degrees) {
        return degrees * PI / 180.0f;
    }

    float Square(float value) {
        return value * value;
    }
    float DensestWindowCenter(std::vector<float>& values, float width, float* shareInside = nullptr) {
        if (values.empty()) { if (shareInside) *shareInside = 0.0f; return 0.0f; }
        std::sort(values.begin(), values.end());
        size_t best = 0, bestCount = 0, hi = 0;
        for (size_t lo = 0; lo < values.size(); ++lo) {
            if (hi < lo) hi = lo;
            while (hi < values.size() && values[hi] - values[lo] <= width) ++hi;
            if (hi - lo > bestCount) { bestCount = hi - lo; best = lo; }
        }
        double sum = 0.0;
        for (size_t i = best; i < best + bestCount; ++i) sum += values[i];
        if (shareInside) *shareInside = static_cast<float>(bestCount) / static_cast<float>(values.size());
        return static_cast<float>(sum / static_cast<double>(bestCount));
    }
    float Percentile(std::vector<float>& values, float fraction) {
        if (values.empty()) return 0.0f;

        size_t index = static_cast<size_t>(fraction * static_cast<float>(values.size() - 1) + 0.5f);
        index = std::min(index, values.size() - 1);
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(index), values.end());
        return values[index];
    }
    HumanoidDetector::Point3 Subtract(const HumanoidDetector::Point3& a,
                                      const HumanoidDetector::Point3& b) {
        return { a.x - b.x, a.y - b.y, a.z - b.z };
    }

    HumanoidDetector::Point3 Cross(const HumanoidDetector::Point3& a,
                                   const HumanoidDetector::Point3& b) {
        return {
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        };
    }

    float Dot(const HumanoidDetector::Point3& a, const HumanoidDetector::Point3& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    float Length(const HumanoidDetector::Point3& a) {
        return std::sqrt(Dot(a, a));
    }

    HumanoidDetector::Point3 Normalize(const HumanoidDetector::Point3& a) {
        const float length = Length(a);
        if (length < 0.0001f) return {};
        return { a.x / length, a.y / length, a.z / length };
    }
    float Blend(float current, float target, float amount) {
        return current + (target - current) * amount;
    }

    int BlendInt(int current, int target, float amount) {
        return static_cast<int>(std::lround(Blend(static_cast<float>(current),
                                                  static_cast<float>(target), amount)));
    }
    float FractionInside(int aMinX, int aMinY, int aMaxX, int aMaxY,
                         int bMinX, int bMinY, int bMaxX, int bMaxY) {
        const int overlapWidth = std::min(aMaxX, bMaxX) - std::max(aMinX, bMinX) + 1;
        const int overlapHeight = std::min(aMaxY, bMaxY) - std::max(aMinY, bMinY) + 1;
        if (overlapWidth <= 0 || overlapHeight <= 0) return 0.0f;

        const float areaA = static_cast<float>(std::max(1, aMaxX - aMinX + 1)) *
                            static_cast<float>(std::max(1, aMaxY - aMinY + 1));
        return static_cast<float>(overlapWidth) * static_cast<float>(overlapHeight) / areaA;
    }
    float FloorLimitMm(float depthMm, float baseMm, float growthMm) {
        return baseMm + growthMm * Square(depthMm / 1000.0f);
    }
}

HumanoidDetector::HumanoidDetector()
    : random(12345) {
    const Humanoid::BodyShapeConstraints& body = Humanoid::GetBodyShapeConstraints();
    minimumPersonHeightM = body.minimumHeightM;
    maximumPersonHeightM = body.maximumHeightM;
    minimumPersonWidthM = body.minimumWidthM;
    maximumPersonWidthM = body.maximumWidthM;
    maximumPersonDepthM = body.maximumDepthM;
}

void HumanoidDetector::Cluster::Add(int pointIndex, const Point& point) {
    if (pointIndices.empty()) {
        minX = maxX = point.x;
        minY = maxY = point.y;
    } else {
        minX = std::min(minX, point.x);
        maxX = std::max(maxX, point.x);
        minY = std::min(minY, point.y);
        maxY = std::max(maxY, point.y);
    }
    pointIndices.push_back(pointIndex);
}

float HumanoidDetector::Distance(const Point3& a, const Point3& b) {
    return Length(Subtract(a, b));
}

int HumanoidDetector::ClaimPersonId() {
    const int limit = std::clamp(maxPeople, 0, static_cast<int>(sizeof(personIdInUse)));
    for (int i = 0; i < limit; ++i) {
        if (!personIdInUse[i]) {
            personIdInUse[i] = true;
            return i;
        }
    }
    return -1;
}

void HumanoidDetector::FreePersonId(int id) {
    if (id >= 0 && id < static_cast<int>(sizeof(personIdInUse))) {
        personIdInUse[id] = false;
    }
}

HumanoidDetector::CameraModel HumanoidDetector::GetCameraModel(const DepthFrame& frame) const {
    CameraModel camera;

    if (frame.fx > 0.0f && frame.fy > 0.0f) {
        camera.fx = frame.fx;
        camera.fy = frame.fy;
        camera.cx = frame.cx > 0.0f ? frame.cx : (static_cast<float>(frame.width) - 1.0f) * 0.5f;
        camera.cy = frame.cy > 0.0f ? frame.cy : (static_cast<float>(frame.height) - 1.0f) * 0.5f;
        return camera;
    }

    const float horizontalFov = DegreesToRadians(frame.isKinectV2 ? 70.0f : 57.0f);
    const float verticalFov = DegreesToRadians(frame.isKinectV2 ? 60.0f : 43.5f);

    camera.cx = (static_cast<float>(frame.width) - 1.0f) * 0.5f;
    camera.cy = (static_cast<float>(frame.height) - 1.0f) * 0.5f;
    camera.fx = 0.5f * static_cast<float>(frame.width) / std::tan(horizontalFov * 0.5f);
    camera.fy = 0.5f * static_cast<float>(frame.height) / std::tan(verticalFov * 0.5f);
    return camera;
}

std::vector<HumanoidDetector::Point> HumanoidDetector::BuildPointCloud(
    const DepthFrame& frame, const CameraModel& camera, const SensorSettings& sensor) const {
    std::vector<Point> points;

    const float nearLimit = std::max(minDistanceMm, sensor.nearLimitMm);
    const int step = std::max(1, sensor.pointStep);
    points.reserve(static_cast<size_t>((frame.width / step + 1) * (frame.height / step + 1)));

    for (int y = 0; y < frame.height; y += step) {
        for (int x = 0; x < frame.width; x += step) {
            const float depth = frame.data[static_cast<size_t>(y) * frame.width + x];

            if (!(depth > nearLimit && depth < maxDistanceMm)) continue;

            Point point;
            point.x = x;
            point.y = y;
            point.position.x = (static_cast<float>(x) - camera.cx) * depth / camera.fx;
            point.position.y = (static_cast<float>(y) - camera.cy) * depth / camera.fy;
            point.position.z = depth;

            point.height = -point.position.y;
            points.push_back(point);
        }
    }

    return points;
}

const HumanoidDetector::Track* HumanoidDetector::FindTrackedPersonAt(int pixelX, int pixelY) const {
    for (const Track& track : tracks) {
        const int marginX = (track.maxX - track.minX) / 5;
        const int marginY = (track.maxY - track.minY) / 5;
        if (pixelX >= track.minX - marginX && pixelX <= track.maxX + marginX &&
            pixelY >= track.minY - marginY && pixelY <= track.maxY + marginY) {
            return &track;
        }
    }
    return nullptr;
}

bool HumanoidDetector::IsInsideTrackedPerson(int pixelX, int pixelY) const {
    return FindTrackedPersonAt(pixelX, pixelY) != nullptr;
}

void HumanoidDetector::UpdateFloor(const std::vector<Point>& points, const DepthFrame& frame,
                                   const SensorSettings& sensor) {
    if (!enableFloorRemoval) {
        floor.valid = false;
        return;
    }

    ++framesSinceFloorUpdate;
    if (floorHoldFrames > 0) {
        --floorHoldFrames;
        return;
    }

    const bool needsFreshFloor = floorNeedsFreshStart || !floor.valid;
    if (!needsFreshFloor && framesSinceFloorUpdate < floorUpdateIntervalFrames) return;
    framesSinceFloorUpdate = 0;
    const int firstRow = static_cast<int>(static_cast<float>(frame.height) * 0.45f);
    std::vector<Point3> samples;

    for (const Point& point : points) {
        if (point.y < firstRow) continue;

        if (IsInsideTrackedPerson(point.x, point.y)) continue;

        samples.push_back(point.position);
    }

    if (samples.size() > 4000) {
        const size_t stride = samples.size() / 4000;
        std::vector<Point3> reduced;
        reduced.reserve(4000 + 1);
        for (size_t i = 0; i < samples.size(); i += stride) {
            reduced.push_back(samples[i]);
        }
        samples = std::move(reduced);
    }

    bool foundFloor = false;
    Plane measured;
    int currentSupport = 0;

    if (samples.size() >= static_cast<size_t>(floorMinimumSamples)) {
        struct Candidate {
            Point3 normal;
            float distance = 0.0f;
            int inliers = 0;
        };

        auto countInliers = [&](const Point3& normal, float distance) {
            int inliers = 0;
            for (const Point3& sample : samples) {
                const float error = std::fabs(Dot(normal, sample) + distance);
                if (error <= FloorLimitMm(sample.z, sensor.floorBaseMm, sensor.floorGrowthMm)) ++inliers;
            }
            return inliers;
        };
        currentSupport = floor.valid ? countInliers(floor.normal, floor.distance) : 0;

        std::vector<Point3> few;
        {
            const size_t stride = std::max<size_t>(1, samples.size() / 1500);
            for (size_t i = 0; i < samples.size(); i += stride) few.push_back(samples[i]);
        }
        auto layering = [&](const Point3& n) {
            std::array<int, 128> hist{};
            for (const Point3& p : few) {
                const float d = -Dot(n, p);
                if (d < 150.0f || d > 3500.0f) continue;
                ++hist[static_cast<size_t>(d / 30.0f) & 127];
            }
            double score = 0.0;
            for (const int v : hist) score += static_cast<double>(v) * v;
            return score;
        };
        auto upFrom = [](float tiltRight, float tiltForward) { return Normalize(Point3{ tiltRight, -1.0f, -tiltForward }); };
        float bestPitch = 0.0f, bestRoll = 0.0f;
        double bestScore = -1.0;
        for (float pitch = -0.72f; pitch <= 0.72f; pitch += 0.04f) {
            for (float roll = -0.14f; roll <= 0.14f; roll += 0.035f) {
                const double s = layering(upFrom(roll, pitch));
                if (s > bestScore) { bestScore = s; bestPitch = pitch; bestRoll = roll; }
            }
        }
        for (float pitch = bestPitch - 0.04f; pitch <= bestPitch + 0.04f; pitch += 0.01f) {
            for (float roll = bestRoll - 0.035f; roll <= bestRoll + 0.035f; roll += 0.01f) {
                const double s = layering(upFrom(roll, pitch));
                if (s > bestScore) { bestScore = s; bestPitch = pitch; bestRoll = roll; }
            }
        }
        Point3 upNormal = upFrom(bestRoll, bestPitch);
        bool orientationLocked = false;
        if (floor.valid && !needsFreshFloor) {
            const float agreement = Dot(floor.normal, upNormal);
            if (layering(floor.normal) >= (agreement > 0.97f ? 0.6 : 0.8) * bestScore) { upNormal = floor.normal; orientationLocked = true; }
        }

        {
            Point3 up = upNormal;
            const float binMm = 50.0f;
            const int bins = static_cast<int>(3500.0f / binMm) + 2;
            std::vector<int> hist(static_cast<size_t>(bins), 0);
            std::vector<float> along(samples.size(), 0.0f);
            for (size_t i = 0; i < samples.size(); ++i) {
                const float d = -Dot(up, samples[i]);
                along[i] = d;
                if (d >= 150.0f && d <= 3500.0f) ++hist[static_cast<size_t>(d / binMm)];
            }
            auto mass = [&](int bin) {
                int sum = 0;
                for (int k = bin - 1; k <= bin + 1; ++k) if (k >= 0 && k < bins) sum += hist[static_cast<size_t>(k)];
                return sum;
            };
            int peak = 0;
            for (int bin = 0; bin < bins; ++bin) peak = std::max(peak, mass(bin));
            const int needed = std::max(floorMinimumSamples, static_cast<int>(floorLowestShare * static_cast<float>(peak)));
            int chosenBin = -1;
            for (int bin = bins - 2; bin >= 1; --bin) {
                const int m = mass(bin);
                if (m >= needed && m >= mass(bin + 1) && m >= mass(bin - 1)) { chosenBin = bin; break; }
            }
            if (chosenBin >= 0 && static_cast<float>(mass(chosenBin)) >= floorLowCoverage * static_cast<float>(samples.size())) {
                double sum = 0.0; int count = 0;
                for (const float d : along) {
                    if (std::fabs(d - (static_cast<float>(chosenBin) + 0.5f) * binMm) <= 1.5f * binMm) { sum += d; ++count; }
                }
                measured.valid = count > 0;
                measured.normal = up;
                measured.distance = count > 0 ? static_cast<float>(sum / count) : 0.0f;
                if (measured.valid && !orientationLocked) {
                    for (int pass = 0; pass < 2; ++pass) {
                        const Plane before = measured;
                        RefinePlane(measured, samples, sensor.floorBaseMm, sensor.floorGrowthMm);
                        if (std::fabs(measured.normal.y) < floorMinimumNormalY || Dot(measured.normal, before.normal) < 0.985f ||
                            std::fabs(measured.distance - before.distance) > 150.0f) { measured = before; break; }
                    }
                }
                foundFloor = measured.valid && measured.distance >= 150.0f && measured.distance <= 3500.0f;
            }
        }
    }

    if (!foundFloor) {
        ++floorDisagreeCount;
        if (floorDisagreeCount > floorLossAttempts) {
            floor.valid = false;
        }
        return;
    }

    if (needsFreshFloor) {
        floor = measured;
        floorNeedsFreshStart = false;
        floorDisagreeCount = 0;
        return;
    }

    const bool similar = Dot(floor.normal, measured.normal) > 0.9945f &&
                         std::fabs(floor.distance - measured.distance) < 120.0f;

    if (!similar && floor.distance - measured.distance > 120.0f && currentSupport >= floorMinimumSamples) {
        floorDisagreeCount = 0;
        return;
    }

    if (similar) {
        Point3 blended;
        blended.x = Blend(floor.normal.x, measured.normal.x, 0.25f);
        blended.y = Blend(floor.normal.y, measured.normal.y, 0.25f);
        blended.z = Blend(floor.normal.z, measured.normal.z, 0.25f);
        floor.normal = Normalize(blended);
        floor.distance = Blend(floor.distance, measured.distance, 0.25f);
        floorDisagreeCount = 0;
        return;
    }

    ++floorDisagreeCount;
    if (floorDisagreeCount >= 3) {
        floor = measured;
        floorDisagreeCount = 0;
    }
}

void HumanoidDetector::RefinePlane(Plane& plane, const std::vector<Point3>& samples,
                                   float baseMm, float growthMm) const {
    const float normalParts[3] = { std::fabs(plane.normal.x), std::fabs(plane.normal.y),
                                   std::fabs(plane.normal.z) };
    int wAxis = 1;
    if (normalParts[0] >= normalParts[1] && normalParts[0] >= normalParts[2]) wAxis = 0;
    else if (normalParts[2] >= normalParts[1] && normalParts[2] >= normalParts[0]) wAxis = 2;
    const int uAxis = (wAxis + 1) % 3;
    const int vAxis = (wAxis + 2) % 3;

    double sumU = 0, sumV = 0, sumW = 0;
    double sumUU = 0, sumUV = 0, sumVV = 0, sumUW = 0, sumVW = 0;
    double count = 0;

    for (const Point3& sample : samples) {
        const float error = std::fabs(Dot(plane.normal, sample) + plane.distance);
        if (error > FloorLimitMm(sample.z, baseMm, growthMm)) continue;

        const float parts[3] = { sample.x, sample.y, sample.z };
        const double u = parts[uAxis];
        const double v = parts[vAxis];
        const double w = parts[wAxis];

        sumU += u;
        sumV += v;
        sumW += w;
        sumUU += u * u;
        sumUV += u * v;
        sumVV += v * v;
        sumUW += u * w;
        sumVW += v * w;
        count += 1.0;
    }

    if (count < 20.0) return;
    const double m00 = sumUU, m01 = sumUV, m02 = sumU;
    const double m10 = sumUV, m11 = sumVV, m12 = sumV;
    const double m20 = sumU,  m21 = sumV,  m22 = count;

    const double determinant = m00 * (m11 * m22 - m12 * m21) -
                               m01 * (m10 * m22 - m12 * m20) +
                               m02 * (m10 * m21 - m11 * m20);
    if (std::fabs(determinant) < 1e-3) return;

    const double a = (sumUW * (m11 * m22 - m12 * m21) -
                      m01 * (sumVW * m22 - m12 * sumW) +
                      m02 * (sumVW * m21 - m11 * sumW)) / determinant;
    const double b = (m00 * (sumVW * m22 - m12 * sumW) -
                      sumUW * (m10 * m22 - m12 * m20) +
                      m02 * (m10 * sumW - sumVW * m20)) / determinant;
    const double c = (m00 * (m11 * sumW - sumVW * m21) -
                      m01 * (m10 * sumW - sumVW * m20) +
                      sumUW * (m10 * m21 - m11 * m20)) / determinant;
    const double length = std::sqrt(a * a + b * b + 1.0);
    float newParts[3] = { 0, 0, 0 };
    newParts[uAxis] = static_cast<float>(a / length);
    newParts[vAxis] = static_cast<float>(b / length);
    newParts[wAxis] = static_cast<float>(-1.0 / length);
    Point3 newNormal = { newParts[0], newParts[1], newParts[2] };
    float newDistance = static_cast<float>(c / length);

    if (Dot(newNormal, plane.normal) < 0.0f) {
        newNormal = { -newNormal.x, -newNormal.y, -newNormal.z };
        newDistance = -newDistance;
    }

    if (Dot(newNormal, plane.normal) < 0.9f) return;

    plane.normal = newNormal;
    plane.distance = newDistance;
}

void HumanoidDetector::ApplyFloor(std::vector<Point>& points, const SensorSettings& sensor) const {
    if (!floor.valid) return;

    for (Point& point : points) {
        point.height = Dot(floor.normal, point.position) + floor.distance;
        point.isBackdrop = point.height <= FloorLimitMm(point.position.z,
                                                     sensor.floorBaseMm, sensor.floorGrowthMm);
    }
}

void HumanoidDetector::UpdateWalls(const std::vector<Point>& points, const DepthFrame& frame,
                                   const SensorSettings& sensor) {
    (void)frame;
    if (!enableWallRemoval) {
        walls.clear();
        wallTrials.clear();
        return;
    }

    ++framesSinceWallUpdate;
    if (framesSinceWallUpdate < wallUpdateIntervalFrames) return;
    framesSinceWallUpdate = 0;
    const Point3 up = floor.valid ? floor.normal : Point3{ 0.0f, -1.0f, 0.0f };

    std::vector<Point3> samples;
    for (const Point& point : points) {
        if (point.isBackdrop) continue;
        if (point.position.z > wallMaximumDistanceMm) continue;
        if (IsInsideTrackedPerson(point.x, point.y)) continue;
        samples.push_back(point.position);
    }

    if (samples.size() > 4000) {
        const size_t stride = samples.size() / 4000;
        std::vector<Point3> reduced;
        for (size_t i = 0; i < samples.size(); i += stride) reduced.push_back(samples[i]);
        samples = std::move(reduced);
    }

    std::vector<Plane> measured;
    const size_t minimumInliers = std::max<size_t>(150, static_cast<size_t>(wallMinimumShare * static_cast<float>(samples.size())));

    for (int wallIndex = 0; wallIndex < 2 && samples.size() >= minimumInliers; ++wallIndex) {
        std::uniform_int_distribution<size_t> pickSample(0, samples.size() - 1);
        Plane best;
        size_t bestInliers = 0;

        for (int attempt = 0; attempt < 100; ++attempt) {
            const Point3& a = samples[pickSample(random)];
            const Point3& b = samples[pickSample(random)];
            const Point3& c = samples[pickSample(random)];
            if (Distance(a, b) < 250.0f || Distance(a, c) < 250.0f || Distance(b, c) < 250.0f) continue;

            Point3 normal = Normalize(Cross(Subtract(b, a), Subtract(c, a)));
            if (std::fabs(Dot(normal, up)) > 0.25f) continue;
            float distance = -Dot(normal, a);
            if (distance < 0.0f) {
                normal = { -normal.x, -normal.y, -normal.z };
                distance = -distance;
            }
            if (distance < 300.0f) continue;

            size_t inliers = 0;
            for (const Point3& sample : samples) {
                const float error = std::fabs(Dot(normal, sample) + distance);
                if (error <= FloorLimitMm(sample.z, sensor.wallBaseMm, sensor.wallGrowthMm)) ++inliers;
            }
            if (inliers > bestInliers) {
                bestInliers = inliers;
                best.valid = true;
                best.normal = normal;
                best.distance = distance;
            }
        }

        if (!best.valid || bestInliers < minimumInliers) break;

        for (int pass = 0; pass < 2; ++pass) {
            RefinePlane(best, samples, sensor.wallBaseMm, sensor.wallGrowthMm);
        }
        const Point3 sideways = Normalize(Cross(up, best.normal));
        std::vector<float> sidewaysValues;
        std::vector<float> upValues;
        std::vector<float> sidewaysForCells;
        std::vector<float> upForCells;
        std::vector<Point3> rest;
        for (const Point3& sample : samples) {
            const float error = std::fabs(Dot(best.normal, sample) + best.distance);
            if (error <= FloorLimitMm(sample.z, sensor.wallBaseMm, sensor.wallGrowthMm)) {
                sidewaysValues.push_back(Dot(sideways, sample));
                upValues.push_back(Dot(up, sample));
                sidewaysForCells.push_back(sidewaysValues.back());
                upForCells.push_back(upValues.back());
            } else {
                rest.push_back(sample);
            }
        }

        const float sidewaysLow = Percentile(sidewaysValues, 0.02f);
        const float sidewaysHigh = Percentile(sidewaysValues, 0.98f);
        const float upLow = Percentile(upValues, 0.02f);
        const float upHigh = Percentile(upValues, 0.98f);
        const float width = sidewaysHigh - sidewaysLow;
        const float height = upHigh - upLow;
        const float cellMm = 100.0f;
        const int cellsWide = static_cast<int>(width / cellMm) + 1;
        const int cellsHigh = static_cast<int>(height / cellMm) + 1;
        std::vector<uint8_t> cellUsed(static_cast<size_t>(cellsWide) * static_cast<size_t>(cellsHigh), 0);
        int usedCells = 0;
        for (size_t i = 0; i < sidewaysForCells.size(); ++i) {
            if (sidewaysForCells[i] < sidewaysLow || sidewaysForCells[i] > sidewaysHigh) continue;
            if (upForCells[i] < upLow || upForCells[i] > upHigh) continue;
            const int cx = std::min(cellsWide - 1, static_cast<int>((sidewaysForCells[i] - sidewaysLow) / cellMm));
            const int cy = std::min(cellsHigh - 1, static_cast<int>((upForCells[i] - upLow) / cellMm));
            uint8_t& used = cellUsed[static_cast<size_t>(cy) * static_cast<size_t>(cellsWide) + static_cast<size_t>(cx)];
            if (!used) {
                used = 1;
                ++usedCells;
            }
        }
        const float coverage = static_cast<float>(usedCells) / static_cast<float>(cellsWide * cellsHigh);

        if (width >= wallMinimumWidthM * 1000.0f && height >= wallMinimumHeightM * 1000.0f &&
            coverage >= wallMinimumCoverage) {
            measured.push_back(best);
        }
        samples = std::move(rest);
    }
    std::vector<uint8_t> trialSeen(wallTrials.size(), 0);
    for (const Plane& plane : measured) {
        bool matched = false;
        for (size_t t = 0; t < wallTrials.size(); ++t) {
            WallTrial& trial = wallTrials[t];
            if (Dot(trial.plane.normal, plane.normal) < 0.985f) continue;
            if (std::fabs(trial.plane.distance - plane.distance) > 200.0f) continue;

            Point3 blended;
            blended.x = Blend(trial.plane.normal.x, plane.normal.x, 0.3f);
            blended.y = Blend(trial.plane.normal.y, plane.normal.y, 0.3f);
            blended.z = Blend(trial.plane.normal.z, plane.normal.z, 0.3f);
            trial.plane.normal = Normalize(blended);
            trial.plane.distance = Blend(trial.plane.distance, plane.distance, 0.3f);
            ++trial.agreed;
            trial.missed = 0;
            trialSeen[t] = 1;
            matched = true;
            break;
        }

        if (!matched) {
            WallTrial trial;
            trial.plane = plane;
            wallTrials.push_back(trial);
            trialSeen.push_back(1);
        }
    }

    for (size_t t = 0; t < wallTrials.size(); ++t) {
        if (!trialSeen[t]) ++wallTrials[t].missed;
    }
    wallTrials.erase(std::remove_if(wallTrials.begin(), wallTrials.end(), [](const WallTrial& trial) {
        return trial.missed > 3;
    }), wallTrials.end());

    walls.clear();
    for (const WallTrial& trial : wallTrials) {
        if (trial.agreed >= wallUpdatesToConfirm) walls.push_back(trial.plane);
    }
}
void HumanoidDetector::ApplyWalls(std::vector<Point>& points, const SensorSettings& sensor) const {
    if (walls.empty()) return;

    for (Point& point : points) {
        if (point.isBackdrop) continue;

        if (point.position.z > wallMaximumDistanceMm) continue;

        for (const Plane& wall : walls) {
            const float sideOfWall = Dot(wall.normal, point.position) + wall.distance;
            const float limit = FloorLimitMm(point.position.z, sensor.wallBaseMm, sensor.wallGrowthMm);
            float removeLimit = limit;
            const Track* person = FindTrackedPersonAt(point.x, point.y);
            if (person != nullptr) {
                const Point3 personCenter = { person->x, person->y, person->z };
                const float gapToWall = Dot(wall.normal, personCenter) + wall.distance;
                removeLimit = std::min(limit, std::max(0.0f, 0.5f * gapToWall));
            }
            if (std::fabs(sideOfWall) > removeLimit) continue;

            point.isBackdrop = true;
            break;
        }
    }
}

std::vector<HumanoidDetector::Cluster> HumanoidDetector::FindClusters(
    const std::vector<Point>& points, const DepthFrame& frame, const SensorSettings& sensor,
    const std::vector<int>* onlyThesePoints, float joinScale) const {
    std::vector<Cluster> clusters;
    if (points.empty()) return clusters;

    const int step = std::max(1, sensor.pointStep);
    const int gridWidth = (frame.width + step - 1) / step;
    const int gridHeight = (frame.height + step - 1) / step;
    std::vector<int> cell(static_cast<size_t>(gridWidth) * gridHeight, -1);
    if (onlyThesePoints != nullptr) {
        for (const int index : *onlyThesePoints) {
            const Point& point = points[static_cast<size_t>(index)];
            cell[static_cast<size_t>(point.y / step) * gridWidth + point.x / step] = index;
        }
    } else {
        for (size_t i = 0; i < points.size(); ++i) {
            if (points[i].isBackdrop) continue;
            cell[static_cast<size_t>(points[i].y / step) * gridWidth + points[i].x / step] = static_cast<int>(i);
        }
    }

    std::vector<Cluster> gpuClusters;
    bool haveGpuClusters = false;
    static const bool checkGpu = std::getenv("ONLYKINECT_CUDA_CHECK") != nullptr;
    if (onlyThesePoints == nullptr && useCuda && OnlyKinectCuda::Available()) {
        static bool announced = false;
        if (!announced) { announced = true; std::fprintf(stderr, "OnlyKinect: clustering on the GPU (%s)\n", OnlyKinectCuda::DeviceName()); }
        if (ClustersOnGpu(points, frame, step, gridWidth, gridHeight, cell, sensor, joinScale, gpuClusters)) {
            if (!checkGpu) return gpuClusters;
            haveGpuClusters = true;
        }
    }

    std::vector<uint8_t> visited(cell.size(), 0);
    std::vector<int> stack;
    const int reach = 2;

    for (int gy = 0; gy < gridHeight; ++gy) {
        for (int gx = 0; gx < gridWidth; ++gx) {
            const size_t startCell = static_cast<size_t>(gy) * gridWidth + gx;
            if (visited[startCell] || cell[startCell] < 0) continue;
            visited[startCell] = 1;

            Cluster cluster;
            stack.clear();
            stack.push_back(cell[startCell]);

            while (!stack.empty()) {
                const int currentIndex = stack.back();
                stack.pop_back();

                const Point& current = points[static_cast<size_t>(currentIndex)];
                cluster.Add(currentIndex, current);

                const int currentGx = current.x / step;
                const int currentGy = current.y / step;

                for (int offsetY = -reach; offsetY <= reach; ++offsetY) {
                    for (int offsetX = -reach; offsetX <= reach; ++offsetX) {
                        const int nextGx = currentGx + offsetX;
                        const int nextGy = currentGy + offsetY;
                        if (nextGx < 0 || nextGy < 0 || nextGx >= gridWidth || nextGy >= gridHeight) continue;

                        const size_t nextCell = static_cast<size_t>(nextGy) * gridWidth + nextGx;
                        if (visited[nextCell] || cell[nextCell] < 0) continue;

                        const Point& next = points[static_cast<size_t>(cell[nextCell])];
                        const float averageDepthM = (current.position.z + next.position.z) * 0.0005f;
                        const float joinLimit = joinScale * (sensor.joinBaseMm + sensor.joinGrowthMm * Square(averageDepthM));

                        if (Distance(current.position, next.position) > joinLimit) continue;

                        visited[nextCell] = 1;
                        stack.push_back(cell[nextCell]);
                    }
                }
            }
            if (static_cast<int>(cluster.pointIndices.size()) < minimumFragmentPoints) continue;

            cluster.touchesLeft = cluster.minX <= step;
            cluster.touchesRight = cluster.maxX >= frame.width - step - 1;
            clusters.push_back(std::move(cluster));
        }
    }

    if (haveGpuClusters) {
        auto sorted = [](const std::vector<Cluster>& list) {
            std::vector<std::vector<int>> sets;
            for (const Cluster& cluster : list) { sets.push_back(cluster.pointIndices); std::sort(sets.back().begin(), sets.back().end()); }
            return sets;
        };
        const bool same = sorted(clusters) == sorted(gpuClusters);
        static long checked = 0, different = 0;
        ++checked;
        if (!same) ++different;
        if (!same || checked % 500 == 0) std::fprintf(stderr, "OnlyKinect CUDA check: %ld frames, %ld different (this frame: CPU %zu clusters, GPU %zu)\n", checked, different, clusters.size(), gpuClusters.size());
    }
    return clusters;
}

bool HumanoidDetector::ClustersOnGpu(const std::vector<Point>& points, const DepthFrame& frame, int step, int gridWidth, int gridHeight, const std::vector<int>& cell,
                                     const SensorSettings& sensor, float joinScale, std::vector<Cluster>& result) const {
    const size_t count = cell.size();
    std::vector<float> x(count, 0.0f), y(count, 0.0f), z(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        if (cell[i] < 0) continue;
        const Point3& position = points[static_cast<size_t>(cell[i])].position;
        x[i] = position.x; y[i] = position.y; z[i] = position.z;
    }
    std::vector<int> root(count, -1);
    if (!OnlyKinectCuda::ConnectedComponents(gridWidth, gridHeight, cell.data(), x.data(), y.data(), z.data(), sensor.joinBaseMm, sensor.joinGrowthMm, joinScale, 2, root.data())) return false;

    result.clear();
    std::vector<int> slotOfRoot(count, -1);
    for (size_t i = 0; i < count; ++i) {
        if (cell[i] < 0) continue;
        const int r = root[i];
        if (r < 0 || static_cast<size_t>(r) >= count) return false;
        if (slotOfRoot[static_cast<size_t>(r)] < 0) {
            slotOfRoot[static_cast<size_t>(r)] = static_cast<int>(result.size());
            result.emplace_back();
        }
        result[static_cast<size_t>(slotOfRoot[static_cast<size_t>(r)])].Add(cell[i], points[static_cast<size_t>(cell[i])]);
    }
    std::vector<Cluster> kept;
    for (Cluster& cluster : result) {
        if (static_cast<int>(cluster.pointIndices.size()) < minimumFragmentPoints) continue;
        cluster.touchesLeft = cluster.minX <= step;
        cluster.touchesRight = cluster.maxX >= frame.width - step - 1;
        kept.push_back(std::move(cluster));
    }
    result = std::move(kept);
    return true;
}
std::vector<HumanoidDetector::Cluster> HumanoidDetector::SeparateOversized(
    std::vector<Cluster> clusters, const std::vector<Point>& points, const DepthFrame& frame,
    const SensorSettings& sensor) const {
    std::vector<Cluster> result;

    for (Cluster& cluster : clusters) {
        float left = std::numeric_limits<float>::max();
        float right = -std::numeric_limits<float>::max();
        float near = std::numeric_limits<float>::max();
        float far = -std::numeric_limits<float>::max();
        float bottom = std::numeric_limits<float>::max();
        float top = -std::numeric_limits<float>::max();

        for (const int index : cluster.pointIndices) {
            const Point& point = points[static_cast<size_t>(index)];
            left = std::min(left, point.position.x);
            right = std::max(right, point.position.x);
            near = std::min(near, point.position.z);
            far = std::max(far, point.position.z);
            bottom = std::min(bottom, point.height);
            top = std::max(top, point.height);
        }

        const bool oversized = (right - left) > maximumPersonWidthM * 1400.0f ||
                               (far - near) > maximumPersonDepthM * 1300.0f ||
                               (top - bottom) > (maximumPersonHeightM + 0.3f) * 1000.0f;

        bool replaced = false;
        if (oversized) {
            const float scales[2] = { 0.6f, 0.4f };
            for (const float scale : scales) {
                std::vector<Cluster> pieces = FindClusters(points, frame, sensor, &cluster.pointIndices, scale);
                if (pieces.size() >= 2) {
                    for (Cluster& piece : pieces) result.push_back(std::move(piece));
                    replaced = true;
                    break;
                }
            }
        }

        if (!replaced) result.push_back(std::move(cluster));
    }

    return result;
}
std::vector<HumanoidDetector::Cluster> HumanoidDetector::AttachHeads(
    std::vector<Cluster> clusters, const std::vector<Point>& points) const {
    struct Extent {
        float left = 0.0f;
        float right = 0.0f;
        float bottom = 0.0f;
        float top = 0.0f;
        float depth = 0.0f;
    };
    std::vector<Extent> extents(clusters.size());
    for (size_t i = 0; i < clusters.size(); ++i) {
        Extent& extent = extents[i];
        extent.left = extent.bottom = std::numeric_limits<float>::max();
        extent.right = extent.top = -std::numeric_limits<float>::max();

        for (const int index : clusters[i].pointIndices) {
            const Point& point = points[static_cast<size_t>(index)];
            extent.left = std::min(extent.left, point.position.x);
            extent.right = std::max(extent.right, point.position.x);
            extent.bottom = std::min(extent.bottom, point.height);
            extent.top = std::max(extent.top, point.height);
            extent.depth += point.position.z;
        }
        extent.depth /= static_cast<float>(clusters[i].pointIndices.size());
    }

    std::vector<uint8_t> merged(clusters.size(), 0);

    for (size_t small = 0; small < clusters.size(); ++small) {
        const Extent& head = extents[small];
        if (head.right - head.left > 450.0f || head.top - head.bottom > 450.0f) continue;

        int bestBody = -1;
        float bestGap = 200.0f;

        for (size_t big = 0; big < clusters.size(); ++big) {
            if (big == small || merged[big]) continue;
            if (clusters[big].pointIndices.size() < clusters[small].pointIndices.size() * 2) continue;

            const Extent& body = extents[big];
            if (body.top - body.bottom < 500.0f) continue;
            const float gap = head.bottom - body.top;
            if (gap > bestGap || gap < -150.0f) continue;
            if (head.top < body.top - 100.0f) continue;
            if (head.left > body.right + 100.0f || head.right < body.left - 100.0f) continue;
            if (std::fabs(head.depth - body.depth) > 400.0f) continue;

            bestGap = gap;
            bestBody = static_cast<int>(big);
        }

        if (bestBody < 0) continue;

        Cluster& body = clusters[static_cast<size_t>(bestBody)];
        for (const int index : clusters[small].pointIndices) {
            body.Add(index, points[static_cast<size_t>(index)]);
        }
        body.touchesLeft = body.touchesLeft || clusters[small].touchesLeft;
        body.touchesRight = body.touchesRight || clusters[small].touchesRight;
        Extent& bodyExtent = extents[static_cast<size_t>(bestBody)];
        bodyExtent.left = std::min(bodyExtent.left, head.left);
        bodyExtent.right = std::max(bodyExtent.right, head.right);
        bodyExtent.top = std::max(bodyExtent.top, head.top);

        merged[small] = 1;
    }

    std::vector<Cluster> result;
    for (size_t i = 0; i < clusters.size(); ++i) {
        if (!merged[i]) result.push_back(std::move(clusters[i]));
    }
    return result;
}
std::vector<HumanoidDetector::Cluster> HumanoidDetector::SplitWideClusters(
    const std::vector<Cluster>& clusters, const std::vector<Point>& points) const {
    std::vector<Cluster> result;
    std::vector<Cluster> waiting(clusters.begin(), clusters.end());

    int splitsLeft = 8;

    while (!waiting.empty()) {
        Cluster cluster = std::move(waiting.back());
        waiting.pop_back();

        float leftMm = std::numeric_limits<float>::max();
        float rightMm = -std::numeric_limits<float>::max();
        for (const int index : cluster.pointIndices) {
            leftMm = std::min(leftMm, points[static_cast<size_t>(index)].position.x);
            rightMm = std::max(rightMm, points[static_cast<size_t>(index)].position.x);
        }

        const float widthM = (rightMm - leftMm) / 1000.0f;
        if (widthM <= maximumPersonWidthM || splitsLeft <= 0) {
            result.push_back(std::move(cluster));
            continue;
        }
        const float columnMm = 40.0f;
        const int columnCount = static_cast<int>((rightMm - leftMm) / columnMm) + 1;
        std::vector<int> counts(static_cast<size_t>(columnCount), 0);
        for (const int index : cluster.pointIndices) {
            const float x = points[static_cast<size_t>(index)].position.x;
            ++counts[static_cast<size_t>((x - leftMm) / columnMm)];
        }
        const float averagePerColumn =
            static_cast<float>(cluster.pointIndices.size()) / static_cast<float>(columnCount);
        int gapColumn = -1;
        float smallestCount = averagePerColumn * 0.15f;

        for (int column = std::max(1, columnCount / 5);
             column < std::min(columnCount - 1, columnCount * 4 / 5); ++column) {
            const float nearby = static_cast<float>(counts[static_cast<size_t>(column - 1)] +
                                                    counts[static_cast<size_t>(column)] +
                                                    counts[static_cast<size_t>(column + 1)]) / 3.0f;
            if (nearby < smallestCount) {
                smallestCount = nearby;
                gapColumn = column;
            }
        }

        if (gapColumn < 0) {
            result.push_back(std::move(cluster));
            continue;
        }

        const float splitX = leftMm + (static_cast<float>(gapColumn) + 0.5f) * columnMm;
        Cluster leftPart;
        Cluster rightPart;
        for (const int index : cluster.pointIndices) {
            if (points[static_cast<size_t>(index)].position.x <= splitX) {
                leftPart.Add(index, points[static_cast<size_t>(index)]);
            } else {
                rightPart.Add(index, points[static_cast<size_t>(index)]);
            }
        }
        if (static_cast<int>(leftPart.pointIndices.size()) < minimumPointCount ||
            static_cast<int>(rightPart.pointIndices.size()) < minimumPointCount) {
            result.push_back(std::move(cluster));
            continue;
        }

        leftPart.touchesLeft = cluster.touchesLeft;
        rightPart.touchesRight = cluster.touchesRight;

        --splitsLeft;
        waiting.push_back(std::move(leftPart));
        waiting.push_back(std::move(rightPart));
    }

    return result;
}
HumanoidDetector::HeadBox HumanoidDetector::DetectHead(const Cluster& cluster,
                                                       const std::vector<Point>& points,
                                                       float topHeightMm) const {
    HeadBox result;
    const Humanoid::HeadShapeConstraints& rules = Humanoid::GetHeadShapeConstraints();

    const float bandMm = 30.0f;
    const int bandCount = 20;

    std::vector<std::vector<float>> xInBand(static_cast<size_t>(bandCount));
    for (const int index : cluster.pointIndices) {
        const Point& point = points[static_cast<size_t>(index)];
        int band = static_cast<int>((topHeightMm - point.height) / bandMm);
        if (band < 0) band = 0;
        if (band >= bandCount) continue;
        xInBand[static_cast<size_t>(band)].push_back(point.position.x);
    }
    std::vector<float> bandMin(static_cast<size_t>(bandCount), 0.0f);
    std::vector<float> bandMax(static_cast<size_t>(bandCount), 0.0f);
    std::vector<float> bandWidth(static_cast<size_t>(bandCount), -1.0f);

    for (int band = 0; band < bandCount; ++band) {
        std::vector<float>& values = xInBand[static_cast<size_t>(band)];
        if (values.size() < 3) continue;

        std::sort(values.begin(), values.end());
        size_t first = 0;
        size_t last = values.size() - 1;
        if (values.size() >= 8) {
            ++first;
            --last;
        }

        bandMin[static_cast<size_t>(band)] = values[first];
        bandMax[static_cast<size_t>(band)] = values[last];
        bandWidth[static_cast<size_t>(band)] = values[last] - values[first];
    }
    float capWidthMm = 0.0f;
    float neckWidthMm = -1.0f;
    int neckBand = -1;
    int shouldersBand = -1;

    for (int band = 0; band < bandCount; ++band) {
        const float width = bandWidth[static_cast<size_t>(band)];
        if (width < 0.0f) continue;

        const float capHeightMm = static_cast<float>(band) * bandMm;
        const bool capIsBigEnough = capWidthMm >= rules.minimumWidthM * 1000.0f && capHeightMm >= 100.0f;

        if (neckBand < 0) {
            if (capIsBigEnough && width > capWidthMm * rules.minimumShoulderToHeadRatio) {
                shouldersBand = band;
                break;
            }
            if (capIsBigEnough && width < capWidthMm * 0.8f) {
                neckBand = band;
                neckWidthMm = width;
                continue;
            }
            capWidthMm = std::max(capWidthMm, width);
        } else {
            if (width > neckWidthMm * 1.3f) {
                shouldersBand = band;
                break;
            }
            neckWidthMm = std::min(neckWidthMm, width);
        }
    }

    if (shouldersBand < 0) return result;
    const int headBottomBand = neckBand >= 0 ? neckBand : shouldersBand;

    const float capHeightM = static_cast<float>(headBottomBand) * bandMm / 1000.0f;
    const float capWidthM = capWidthMm / 1000.0f;
    if (capWidthM < rules.minimumWidthM || capWidthM > rules.maximumWidthM) return result;
    if (capHeightM < rules.minimumHeightM || capHeightM > rules.maximumHeightM) return result;
    const int maximumBands = static_cast<int>(rules.boxHeightM * 1000.0f / bandMm);
    const int boxBottomBand = std::min(headBottomBand, maximumBands);
    float headLeft = std::numeric_limits<float>::max();
    float headRight = -std::numeric_limits<float>::max();
    for (int band = 0; band < boxBottomBand; ++band) {
        if (bandWidth[static_cast<size_t>(band)] < 0.0f) continue;
        headLeft = std::min(headLeft, bandMin[static_cast<size_t>(band)]);
        headRight = std::max(headRight, bandMax[static_cast<size_t>(band)]);
    }
    std::vector<float> headX;
    std::vector<float> headZ;
    for (const int index : cluster.pointIndices) {
        const Point& point = points[static_cast<size_t>(index)];
        const int band = std::max(0, static_cast<int>((topHeightMm - point.height) / bandMm));
        if (band >= boxBottomBand) continue;
        if (point.position.x < headLeft || point.position.x > headRight) continue;
        headX.push_back(point.position.x);
        headZ.push_back(point.position.z);
    }
    if (headX.size() < 6) return result;
    const float headMiddle = Percentile(headX, 0.5f);

    std::vector<float> pixelsX;
    std::vector<float> pixelsY;
    for (const int index : cluster.pointIndices) {
        const Point& point = points[static_cast<size_t>(index)];
        const int band = std::max(0, static_cast<int>((topHeightMm - point.height) / bandMm));
        if (band >= boxBottomBand) continue;
        if (std::fabs(point.position.x - headMiddle) > 140.0f) continue;
        pixelsX.push_back(static_cast<float>(point.x));
        pixelsY.push_back(static_cast<float>(point.y));
    }
    if (pixelsX.size() < 6) return result;

    const int boxMinX = static_cast<int>(Percentile(pixelsX, 0.02f));
    const int boxMaxX = static_cast<int>(Percentile(pixelsX, 0.98f));
    const int boxMinY = static_cast<int>(Percentile(pixelsY, 0.02f));
    const int boxMaxY = static_cast<int>(Percentile(pixelsY, 0.98f));

    result.found = true;
    result.widthM = capWidthM;
    result.worldX = headMiddle;
    result.worldZ = Percentile(headZ, 0.5f);
    result.minX = boxMinX;
    result.maxX = boxMaxX;
    result.minY = boxMinY;
    result.maxY = boxMaxY;
    return result;
}
HumanoidDetector::ColorEvidence HumanoidDetector::MeasureColor(const Blob& blob,
                                                               const std::vector<Point>& points,
                                                               const DepthFrame& frame,
                                                               float blobDepthMm) const {
    ColorEvidence evidence;
    if (!useColorEvidence || !frame.color) return evidence;
    if (frame.color->size() < static_cast<size_t>(frame.width) * frame.height * 3) return evidence;
    evidence.available = true;

    const uint8_t* picture = frame.color->data();
    auto looksLikeSkin = [](float r, float g, float b) {
        const float cb = 128.0f - 0.168736f * r - 0.331264f * g + 0.5f * b;
        const float cr = 128.0f + 0.5f * r - 0.418688f * g - 0.081312f * b;
        return cb >= 77.0f && cb <= 127.0f && cr >= 133.0f && cr <= 173.0f && r > g && g > b;
    };

    int pixels = 0;
    int skin = 0;
    int headPixels = 0;
    int headSkin = 0;
    float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumLight = 0.0f;

    for (const int index : blob.cluster.pointIndices) {
        const Point& point = points[static_cast<size_t>(index)];
        const uint8_t* pixel = picture + (static_cast<size_t>(point.y) * frame.width + point.x) * 3;
        const float r = pixel[0], g = pixel[1], b = pixel[2];
        if (r == 0.0f && g == 0.0f && b == 0.0f) continue;

        ++pixels;
        sumR += r;
        sumG += g;
        sumB += b;
        sumLight += 0.299f * r + 0.587f * g + 0.114f * b;
        const bool isSkin = looksLikeSkin(r, g, b);
        if (isSkin) ++skin;

        if (blob.head.found && point.x >= blob.head.minX && point.x <= blob.head.maxX &&
            point.y >= blob.head.minY && point.y <= blob.head.maxY) {
            ++headPixels;
            if (isSkin) ++headSkin;
        }
    }

    if (pixels < 30) return evidence;

    evidence.brightness = sumLight / static_cast<float>(pixels);
    evidence.reliable = evidence.brightness >= darkBrightness && evidence.brightness <= brightBrightness;
    evidence.skinInBody = static_cast<float>(skin) / static_cast<float>(pixels);
    evidence.skinInHead = headPixels >= 8 ? static_cast<float>(headSkin) / static_cast<float>(headPixels) : 0.0f;
    float ringR = 0.0f, ringG = 0.0f, ringB = 0.0f;
    int ringPixels = 0;
    const int rowFrom = blob.minY + (blob.maxY - blob.minY) / 4;
    const int rowTo = blob.minY + (blob.maxY - blob.minY) * 3 / 4;
    for (int side = 0; side < 2; ++side) {
        const int xFirst = side == 0 ? blob.minX - 14 : blob.maxX + 8;
        for (int y = rowFrom; y <= rowTo; y += 2) {
            for (int x = xFirst; x < xFirst + 6; ++x) {
                if (x < 0 || y < 0 || x >= frame.width || y >= frame.height) continue;
                const size_t at = static_cast<size_t>(y) * frame.width + x;
                const float depth = frame.data[at];
                if (depth > 0.0f && depth < blobDepthMm + 150.0f) continue;
                const uint8_t* pixel = picture + at * 3;
                if (pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 0) continue;
                ringR += pixel[0];
                ringG += pixel[1];
                ringB += pixel[2];
                ++ringPixels;
            }
        }
    }
    if (ringPixels >= 12) {
        const float dr = sumR / static_cast<float>(pixels) - ringR / static_cast<float>(ringPixels);
        const float dg = sumG / static_cast<float>(pixels) - ringG / static_cast<float>(ringPixels);
        const float db = sumB / static_cast<float>(pixels) - ringB / static_cast<float>(ringPixels);
        evidence.contrast = std::min(1.0f, std::sqrt(dr * dr + dg * dg + db * db) / 180.0f);
    }

    evidence.supportsHuman = evidence.reliable && blob.head.found &&
        (evidence.skinInHead >= skinInHeadToSupport ||
         (evidence.skinInBody >= skinInBodyToSupport && evidence.contrast >= contrastToSupport));
    return evidence;
}
void HumanoidDetector::ClassifyBlob(Blob& blob, const SensorSettings& sensor) const {
    blob.looksHuman = false;

    if (blob.center.z > sensor.maxNewPersonDistanceMm) { blob.reason = RejectReason::TooFarAway; return; }
    if (blob.inOpening) { blob.reason = RejectReason::Opening; return; }
    if (blob.heightM > maximumNewPersonHeightM) { blob.reason = RejectReason::TooTall; return; }
    if (blob.groundValid) {
        if (blob.topAboveGroundMm > maximumTopAboveFloorMm) { blob.reason = RejectReason::TooTall; return; }
        if (blob.topAboveGroundMm < minimumTopAboveFloorMm) { blob.reason = RejectReason::TooSmall; return; }
        if (blob.bottomAboveGroundMm > maximumBottomAboveFloorMm) { blob.reason = RejectReason::TooFarFromFloor; return; }
    }

    if (blob.heightM < minimumPersonHeightM) { blob.reason = RejectReason::TooSmall; return; }
    if (blob.heightM > maximumPersonHeightM) { blob.reason = RejectReason::TooTall; return; }
    if (blob.widthM < minimumPersonWidthM) { blob.reason = RejectReason::TooNarrow; return; }
    if (blob.widthM > maximumPersonWidthM) { blob.reason = RejectReason::TooWide; return; }
    if (blob.depthM > maximumPersonDepthM) { blob.reason = RejectReason::TooDeep; return; }
    if (blob.planeRoughnessMm > 0.0f && blob.planeRoughnessMm < minimumPlaneRoughnessMm &&
        blob.heightM >= 0.5f && blob.widthM >= 0.25f) {
        blob.reason = RejectReason::PoorBodyShape;
        return;
    }
    if (blob.fillRatio < minimumFillRatio) { blob.reason = RejectReason::TooSparse; return; }
    if (blob.coreFillRatio < minimumCoreFillRatio) { blob.reason = RejectReason::TooSparse; return; }
    if (blob.heightM < minimumHeightToWidth * blob.widthM) { blob.reason = RejectReason::PoorBodyShape; return; }
    if (blob.widthM > flatSheetWidthM && blob.depthM < flatSheetDepthM) { blob.reason = RejectReason::PoorBodyShape; return; }

    if (!allowNewPersonAtImageEdge && (blob.cluster.touchesLeft || blob.cluster.touchesRight)) {
        blob.reason = RejectReason::TooCloseToEdge;
        return;
    }

    blob.looksHuman = true;
}
template <typename PointList>
static float PlaneRoughness(const PointList& points, const std::vector<int>& indices) {
    if (indices.size() < 20) return 0.0f;

    double mean[3] = { 0.0, 0.0, 0.0 };
    for (const int index : indices) {
        const auto& p = points[static_cast<size_t>(index)].position;
        mean[0] += p.x; mean[1] += p.y; mean[2] += p.z;
    }
    const double n = static_cast<double>(indices.size());
    for (double& value : mean) value /= n;

    double c[3][3] = {};
    for (const int index : indices) {
        const auto& p = points[static_cast<size_t>(index)].position;
        const double d[3] = { p.x - mean[0], p.y - mean[1], p.z - mean[2] };
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) c[i][j] += d[i] * d[j];
    }
    for (auto& row : c) for (double& value : row) value /= n;
    const double offDiagonal = c[0][1] * c[0][1] + c[0][2] * c[0][2] + c[1][2] * c[1][2];
    const double q = (c[0][0] + c[1][1] + c[2][2]) / 3.0;
    const double p2 = (c[0][0] - q) * (c[0][0] - q) + (c[1][1] - q) * (c[1][1] - q) + (c[2][2] - q) * (c[2][2] - q) + 2.0 * offDiagonal;
    const double pp = std::sqrt(p2 / 6.0);
    if (pp < 1e-9) return 0.0f;
    double b[3][3];
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) b[i][j] = (c[i][j] - (i == j ? q : 0.0)) / pp;
    const double det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1]) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0]) +
                       b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    const double r = std::clamp(det / 2.0, -1.0, 1.0);
    const double phi = std::acos(r) / 3.0;
    const double smallest = q + 2.0 * pp * std::cos(phi + 2.0 * 3.14159265358979323846 / 3.0);
    return static_cast<float>(std::sqrt(std::max(smallest, 0.0)));
}

std::vector<HumanoidDetector::Blob> HumanoidDetector::MeasureBlobs(
    const std::vector<Cluster>& clusters, const std::vector<Point>& points,
    const DepthFrame& frame, const SensorSettings& sensor) const {
    std::vector<Blob> blobs;
    blobs.reserve(clusters.size());

    const int step = std::max(1, sensor.pointStep);
    std::vector<Cluster> work = clusters;
    for (size_t workIndex = 0; workIndex < work.size(); ++workIndex) {
        const Cluster cluster = work[workIndex];
        bool carvedForTrack = false;
        Blob blob;
        blob.cluster = cluster;

        const size_t count = cluster.pointIndices.size();
        std::vector<float> xs, heights, depths, pixelX, pixelY;
        xs.reserve(count);
        heights.reserve(count);
        depths.reserve(count);
        pixelX.reserve(count);
        pixelY.reserve(count);

        Point3 sum;
        float heightSum = 0.0f;

        for (const int index : cluster.pointIndices) {
            const Point& point = points[static_cast<size_t>(index)];
            xs.push_back(point.position.x);
            heights.push_back(point.height);
            if (!floor.valid || point.height > 250.0f) depths.push_back(point.position.z);
            pixelX.push_back(static_cast<float>(point.x));
            pixelY.push_back(static_cast<float>(point.y));

            sum.x += point.position.x;
            sum.y += point.position.y;
            sum.z += point.position.z;
            heightSum += point.height;
        }

        if (depths.empty()) {
            for (const int index : cluster.pointIndices) depths.push_back(points[static_cast<size_t>(index)].position.z);
        }

        const float n = static_cast<float>(count);
        blob.center = { sum.x / n, sum.y / n, sum.z / n };

        const float low = TRIM;
        const float high = 1.0f - TRIM;

        const float lowestHeight = Percentile(heights, low);
        const float highestHeight = Percentile(heights, high);

        blob.widthM = (Percentile(xs, high) - Percentile(xs, low)) / 1000.0f;
        blob.heightM = (highestHeight - lowestHeight) / 1000.0f;
        blob.depthM = (Percentile(depths, high) - Percentile(depths, low)) / 1000.0f;

        blob.minX = static_cast<int>(Percentile(pixelX, low));
        blob.maxX = static_cast<int>(Percentile(pixelX, high));
        blob.minY = static_cast<int>(Percentile(pixelY, low));
        blob.maxY = static_cast<int>(Percentile(pixelY, high));
        const float cellsWide = static_cast<float>((cluster.maxX - cluster.minX) / step + 1);
        const float cellsHigh = static_cast<float>((cluster.maxY - cluster.minY) / step + 1);
        blob.fillRatio = n / (cellsWide * cellsHigh);
        blob.planeRoughnessMm = PlaneRoughness(points, cluster.pointIndices);
        const int coreLeft = cluster.minX + (cluster.maxX - cluster.minX) * 3 / 10;
        const int coreRight = cluster.minX + (cluster.maxX - cluster.minX) * 7 / 10;
        const int coreTop = cluster.minY + (cluster.maxY - cluster.minY) / 4;
        const int coreBottom = cluster.minY + (cluster.maxY - cluster.minY) * 3 / 4;
        int coreCount = 0;
        for (const int index : cluster.pointIndices) {
            const Point& point = points[static_cast<size_t>(index)];
            if (point.x >= coreLeft && point.x <= coreRight && point.y >= coreTop && point.y <= coreBottom) {
                ++coreCount;
            }
        }
        const float coreCells = static_cast<float>((coreRight - coreLeft) / step + 1) *
                                static_cast<float>((coreBottom - coreTop) / step + 1);
        blob.coreFillRatio = static_cast<float>(coreCount) / coreCells;

        if (floor.valid) {
            blob.groundValid = true;
            blob.bottomAboveGroundMm = std::max(0.0f, lowestHeight);
            blob.topAboveGroundMm = std::max(0.0f, highestHeight);
            blob.centerAboveGroundMm = std::max(0.0f, heightSum / n);
        }

        blob.head = DetectHead(cluster, points, highestHeight);
        if (blob.head.found && blob.widthM < minimumBodyToHeadRatio * blob.head.widthM) {
            blob.head.found = false;
        }
        {
            const float blobDepth = Percentile(depths, 0.5f);
            const float depthM = blobDepth / 1000.0f;
            const float margin = 2.0f * (sensor.joinBaseMm + sensor.joinGrowthMm * Square(depthM));
            const int rowFrom = blob.minY + (blob.maxY - blob.minY) / 4;
            const int rowTo = blob.minY + (blob.maxY - blob.minY) * 3 / 4;

            float share[2] = { 0.0f, 0.0f };
            int sampleCount[2] = { 0, 0 };
            for (int side = 0; side < 2; ++side) {
                const int xFirst = side == 0 ? blob.minX - 10 : blob.maxX + 6;
                int closer = 0;
                for (int y = rowFrom; y <= rowTo; y += 3) {
                    for (int x = xFirst; x < xFirst + 5; ++x) {
                        if (x < 0 || y < 0 || x >= frame.width || y >= frame.height) continue;
                        const float neighbour = frame.data[static_cast<size_t>(y) * frame.width + x];
                        if (!(neighbour > 0.0f)) continue;
                        ++sampleCount[side];
                        if (neighbour < blobDepth - margin) ++closer;
                    }
                }
                if (sampleCount[side] > 0) share[side] = static_cast<float>(closer) / static_cast<float>(sampleCount[side]);
            }
            const bool nearerOnBothSides = sampleCount[0] >= 12 && sampleCount[1] >= 12 && share[0] >= 0.5f && share[1] >= 0.5f;
            const bool shapedLikeAnOpening = blob.planeRoughnessMm < openingMaximumRoughnessMm ||
                                             blob.fillRatio >= openingMinimumFillRatio;
            blob.inOpening = nearerOnBothSides && shapedLikeAnOpening;
        }
        if (blob.heightM < Humanoid::GetHeadShapeConstraints().minimumBodyHeightM) blob.head.found = false;
        if (!backgroundDepth.empty()) {
            int inFront = 0;
            for (const int index : cluster.pointIndices) {
                const Point& point = points[static_cast<size_t>(index)];
                const float roomDepth = backgroundDepth[static_cast<size_t>(point.y / step) * backgroundGridWidth + point.x / step];
                const float depthM = point.position.z / 1000.0f;
                const float margin = sensor.joinBaseMm + sensor.joinGrowthMm * Square(depthM);
                if (point.position.z < roomDepth - margin) ++inFront;
            }
            blob.foregroundRatio = static_cast<float>(inFront) / n;
        }

        blob.color = MeasureColor(blob, points, frame, Percentile(depths, 0.5f));

        ClassifyBlob(blob, sensor);
        if (blob.head.found && !blob.looksHuman && !cluster.carved &&
            (blob.reason == RejectReason::TooDeep || blob.reason == RejectReason::TooWide ||
             blob.reason == RejectReason::TooTall)) {
            Cluster carved;
            carved.carved = true;
            carved.touchesLeft = cluster.touchesLeft;
            carved.touchesRight = cluster.touchesRight;
            for (const int index : cluster.pointIndices) {
                const Point& point = points[static_cast<size_t>(index)];
                if (std::fabs(point.position.x - blob.head.worldX) > 450.0f) continue;
                if (std::fabs(point.position.z - blob.head.worldZ) > 500.0f) continue;
                if (point.height > highestHeight + 60.0f) continue;
                carved.Add(index, point);
            }
            if (static_cast<int>(carved.pointIndices.size()) >= minimumPointCount) {
                work.push_back(std::move(carved));
                continue;
            }
        }
        if (!blob.looksHuman && !cluster.carved &&
            (blob.reason == RejectReason::TooDeep || blob.reason == RejectReason::TooWide ||
             blob.reason == RejectReason::TooTall)) {
            for (const Track& track : tracks) {
                if (track.framesSinceSeen > 10) continue;

                int nearTrack = 0;
                for (const int index : cluster.pointIndices) {
                    const Point& point = points[static_cast<size_t>(index)];
                    if (std::fabs(point.position.x - track.x) < 300.0f && std::fabs(point.position.z - track.z) < 350.0f) ++nearTrack;
                }
                if (nearTrack < minimumPointCount) continue;

                Cluster carved;
                carved.carved = true;
                carved.touchesLeft = cluster.touchesLeft;
                carved.touchesRight = cluster.touchesRight;
                const float highest = track.groundValid ? track.topAboveGroundMm + 250.0f : std::numeric_limits<float>::max();
                for (const int index : cluster.pointIndices) {
                    const Point& point = points[static_cast<size_t>(index)];
                    if (std::fabs(point.position.x - track.x) > 450.0f) continue;
                    if (std::fabs(point.position.z - track.z) > 500.0f) continue;
                    if (point.height > highest) continue;
                    carved.Add(index, point);
                }
                if (static_cast<int>(carved.pointIndices.size()) >= minimumPointCount) {
                    work.push_back(std::move(carved));
                    carvedForTrack = true;
                    break;
                }
            }
            if (carvedForTrack) continue;
        }
        blobs.push_back(std::move(blob));
    }

    return blobs;
}
bool HumanoidDetector::IsLooseMatch(const Blob& blob, const Track& track) const {
    if (blob.widthM < 0.10f || blob.widthM > 2.2f) return false;
    if (blob.heightM < 0.40f || blob.heightM > 2.7f) return false;
    if (blob.depthM > 1.3f) return false;
    if (blob.fillRatio < 0.15f) return false;
    if (track.heightM > 0.0f && blob.heightM > track.heightM * 1.35f + 0.25f) return false;
    if (track.heightM > 0.9f && blob.heightM < track.heightM * 0.4f) return false;
    return true;
}

float HumanoidDetector::TrackDistanceLimit(const Track& track) const {
    const float grown = trackDistanceMm + trackDistanceGrowthMm * static_cast<float>(track.framesSinceSeen);
    return std::min(grown, trackDistanceMm * 1.6f);
}

void HumanoidDetector::MatchTracks(std::vector<Blob>& blobs, const DepthFrame& frame) {
    struct Pair {
        size_t track = 0;
        size_t blob = 0;
        float distance = 0.0f;
    };

    std::vector<Pair> pairs;

    for (Track& track : tracks) track.matchedBlob = -1;

    for (size_t t = 0; t < tracks.size(); ++t) {
        const Track& track = tracks[t];
        Point3 expected = { track.x, track.y, track.z };
        if (track.framesSinceSeen <= framesToPredict) {
            expected.x += track.velocityX;
            expected.y += track.velocityY;
            expected.z += track.velocityZ;
        }

        for (size_t b = 0; b < blobs.size(); ++b) {
            if (!IsLooseMatch(blobs[b], track)) continue;
            const float dx = blobs[b].center.x - expected.x;
            const float dy = (blobs[b].center.y - expected.y) * 0.5f;
            const float dz = blobs[b].center.z - expected.z;
            const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);

            if (distance > TrackDistanceLimit(track)) continue;
            if (distance > 350.0f && blobs[b].color.available && blobs[b].color.reliable) {
                if (track.skinLong >= identityGuardSkin && blobs[b].color.skinInHead < 0.05f) continue;
                if (track.skinLong < identityGuardSkin) {
                    bool onFurniture = false;
                    for (const FurnitureSpot& spot : furnitureSpots) {
                        if (Distance(spot.position, blobs[b].center) < furnitureSpotRadiusMm) { onFurniture = true; break; }
                    }
                    if (onFurniture) continue;
                }
            }
            pairs.push_back({ t, b, distance });
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return a.distance < b.distance;
    });

    std::vector<uint8_t> trackMatched(tracks.size(), 0);

    for (const Pair& pair : pairs) {
        if (trackMatched[pair.track] || blobs[pair.blob].used) continue;

        trackMatched[pair.track] = 1;
        blobs[pair.blob].used = true;

        Track& track = tracks[pair.track];
        const Blob& blob = blobs[pair.blob];
        const bool wasHidden = track.framesSinceSeen > 0;
        track.matchedBlob = static_cast<int>(pair.blob);
        track.planeRoughnessMm = blob.planeRoughnessMm;
        track.fillRatio = blob.fillRatio;

        if (wasHidden) {
            track.x = blob.center.x;
            track.y = blob.center.y;
            track.z = blob.center.z;
            track.velocityX = track.velocityY = track.velocityZ = 0.0f;
            track.minX = blob.minX;
            track.minY = blob.minY;
            track.maxX = blob.maxX;
            track.maxY = blob.maxY;
        } else {
            const float oldX = track.x;
            const float oldY = track.y;
            const float oldZ = track.z;

            track.x = Blend(track.x, blob.center.x, positionSmoothing);
            track.y = Blend(track.y, blob.center.y, positionSmoothing);
            track.z = Blend(track.z, blob.center.z, positionSmoothing);

            track.velocityX = Blend(track.velocityX, track.x - oldX, velocitySmoothing);
            track.velocityY = Blend(track.velocityY, track.y - oldY, velocitySmoothing);
            track.velocityZ = Blend(track.velocityZ, track.z - oldZ, velocitySmoothing);

            track.minX = BlendInt(track.minX, blob.minX, boxSmoothing);
            track.minY = BlendInt(track.minY, blob.minY, boxSmoothing);
            track.maxX = BlendInt(track.maxX, blob.maxX, boxSmoothing);
            track.maxY = BlendInt(track.maxY, blob.maxY, boxSmoothing);
        }
        track.heightM = Blend(track.heightM, blob.heightM, blob.heightM > track.heightM ? 0.3f : 0.02f);
        track.widthM = Blend(track.widthM, blob.widthM, blob.widthM > track.widthM ? 0.3f : 0.02f);

        if (blob.groundValid) {
            track.bottomAboveGroundMm = Blend(track.bottomAboveGroundMm, blob.bottomAboveGroundMm, positionSmoothing);
            track.centerAboveGroundMm = Blend(track.centerAboveGroundMm, blob.centerAboveGroundMm, positionSmoothing);
            track.topAboveGroundMm = Blend(track.topAboveGroundMm, blob.topAboveGroundMm, positionSmoothing);
            track.groundValid = true;
        }
        if (blob.head.found) {
            if (track.head.found) {
                track.head.minX = BlendInt(track.head.minX, blob.head.minX, boxSmoothing);
                track.head.minY = BlendInt(track.head.minY, blob.head.minY, boxSmoothing);
                track.head.maxX = BlendInt(track.head.maxX, blob.head.maxX, boxSmoothing);
                track.head.maxY = BlendInt(track.head.maxY, blob.head.maxY, boxSmoothing);
            } else {
                track.head = blob.head;
            }
            track.framesSinceHead = 0;
        } else {
            ++track.framesSinceHead;
            if (track.framesSinceHead > 8) track.head.found = false;
        }

        if (blob.head.found) track.hasShownHead = true;
        const Point3 here = { track.x, track.y, track.z };
        if (wasHidden || Distance(here, track.stillAnchor) > stillnessToleranceMm) {
            track.stillAnchor = here;
            track.framesStill = 0;
        } else {
            ++track.framesStill;
        }
        if (!track.hasShownHead && track.framesStill > framesStillWithoutHeadToDrop) {
            track.remove = true;
            track.removeReason = "stood still for more than the allowed number of frames and never showed a head, so it was probably furniture";
        }
        if (framesSinceStart > 150) track.maxForeground = std::max(track.maxForeground, blob.foregroundRatio);
        if (ignoreMotionFrames == 0) track.movedMm = std::max(track.movedMm, Distance(track.startPosition, here));
        if (blob.color.available && blob.color.reliable) {
            track.skinHeadAverage = track.colourReliableFrames == 0 ? blob.color.skinInHead
                                                                    : Blend(track.skinHeadAverage, blob.color.skinInHead, 0.05f);
            ++track.colourReliableFrames;
        }
        if (blob.color.available && blob.color.reliable) {
            track.skinLong = track.skinLong < 0.0f ? blob.color.skinInHead : Blend(track.skinLong, blob.color.skinInHead, 0.01f);
            if (track.colourReliableFrames >= 20 && track.skinHeadAverage >= everFaceSkin) track.framesSinceFace = 0;
            else if (track.framesSinceFace < 100000) ++track.framesSinceFace;
        } else if (track.framesSinceFace < 100000) {
            ++track.framesSinceFace;
        }
        const bool everHadFace = track.framesSinceFace < faceMemoryFrames;
        {
            if (track.wanderAnchor.z <= 0.0f) {
                track.wanderAnchor = here;
                track.wanderDev = 0.0f;
                track.localisedFrames = 0;
            } else {
                track.wanderAnchor.x = Blend(track.wanderAnchor.x, here.x, 0.02f);
                track.wanderAnchor.y = Blend(track.wanderAnchor.y, here.y, 0.02f);
                track.wanderAnchor.z = Blend(track.wanderAnchor.z, here.z, 0.02f);
                track.wanderDev = std::max(track.wanderDev * 0.99f, Distance(here, track.wanderAnchor));
                const float zMetres = here.z * 0.001f;
                if (track.wanderDev < localisedBaseMm + localisedGrowthMm * zMetres * zMetres) ++track.localisedFrames;
                else track.localisedFrames = 0;
            }
        }
        const bool provenMover = track.movedMm >= movementToConfirmMm && track.maxForeground >= 0.60f;
        const bool strongNoFace = track.colourReliableFrames >= 120 && track.skinLong >= 0.0f && track.skinLong < noFaceSkinStrong;
        const bool weakNoFace = track.colourReliableFrames >= 150 && track.skinLong >= 0.0f && track.skinLong < noFaceSkinWeak;
        if (dropFurnitureLikePeople && !track.remove && !everHadFace && !provenMover && track.framesAlive > 200 &&
            ((strongNoFace && track.localisedFrames > noFaceLocalisedFramesStrong) || (weakNoFace && track.localisedFrames > framesStillNoFaceToDrop))) {
            track.remove = true;
            std::ostringstream why;
            why << "never a face: it has stayed within " << track.wanderDev << " mm of one spot for " << track.localisedFrames
                << " frames and its head never looked like a face (long average skin in the head " << track.skinLong * 100.0f
                << "%). Probably a coat, a shelf or a door. Its spot is remembered";
            track.removeReason = why.str();
            FurnitureSpot spot;
            spot.position = here;
            spot.framesLeft = furnitureSpotFrames;
            furnitureSpots.push_back(spot);
        }
        if (dropFurnitureLikePeople && !track.remove && !everHadFace && track.framesAlive > 90 && track.colourReliableFrames >= 45 &&
            track.skinHeadAverage < 0.08f && track.localisedFrames > framesLocalisedWhenFaceElsewhere) {
            bool faceElsewhere = false;
            for (const Track& other : tracks) {
                if (other.id != track.id && !other.remove && other.skinLong >= identityGuardSkin && other.framesSinceFace < faceMemoryFrames && other.colourReliableFrames >= 60) { faceElsewhere = true; break; }
            }
            if (faceElsewhere) {
                track.remove = true;
                std::ostringstream why;
                why << "no face for " << track.localisedFrames << " frames while it stayed within " << track.wanderDev
                    << " mm of one spot, and another person in view has a verified face: probably a coat, a shelf or a door. Its spot is remembered";
                track.removeReason = why.str();
                FurnitureSpot spot;
                spot.position = here;
                spot.framesLeft = furnitureSpotFrames;
                furnitureSpots.push_back(spot);
            }
        }
        const bool colourKnown = track.colourReliableFrames >= framesColourReliableToDrop;
        bool movingPersonElsewhere = false;
        if (track.maxForeground < backgroundForegroundMax) {
            for (const Track& other : tracks) {
                if (other.id != track.id && !other.remove && other.maxForeground >= 0.60f && (other.localisedFrames < 45 || other.framesStill < 60) && other.framesAlive > 30) { movingPersonElsewhere = true; break; }
            }
        }
        if (dropFurnitureLikePeople && !track.remove && movingPersonElsewhere && track.framesAlive > framesBackgroundToDrop && track.maxForeground < backgroundForegroundMax &&
            track.localisedFrames > framesBackgroundToDrop && track.skinHeadAverage < faceSkinInHead) {
            track.remove = true;
            std::ostringstream why;
            why << "part of the room: best " << track.maxForeground * 100.0f << "% of its points were ever in front of the room and it has stayed within "
                << track.wanderDev << " mm of one spot for " << track.localisedFrames << " frames. Probably a corner, a door or a coat. Its spot is remembered";
            track.removeReason = why.str();
            FurnitureSpot spot;
            spot.position = here;
            spot.framesLeft = furnitureSpotFrames;
            furnitureSpots.push_back(spot);
        }
        const bool looksLikeFurniture = framesSinceStart > 150 && track.maxForeground < 0.35f && track.movedMm < 250.0f &&
                                        (colourKnown ? (track.framesStill > framesStillNoFaceToDrop && track.skinHeadAverage < faceSkinInHead)
                                                     : track.framesStill > framesStillNoColourToDrop);
        if (dropFurnitureLikePeople && !track.remove && looksLikeFurniture) {
            track.remove = true;
            std::ostringstream why;
            why << (colourKnown ? "furniture-like: " : "furniture-like (no usable colour picture): ") << "it has stood perfectly still for " << track.framesStill << " frames, was never in front of the room (best "
                << track.maxForeground * 100.0f << "% of its points), never moved (" << track.movedMm << " mm) and its head never looked like a face (average skin in the head "
                << track.skinHeadAverage * 100.0f << "%, a face is " << faceSkinInHead * 100.0f << "% or more). Probably a coat, a shelf or a door. Its spot is remembered";
            track.removeReason = why.str();
            FurnitureSpot spot;
            spot.position = here;
            spot.framesLeft = furnitureSpotFrames;
            furnitureSpots.push_back(spot);
        }

        track.framesSinceSeen = 0;
        if (track.provisional) {
            track.movedMm = std::max(track.movedMm, Distance(track.startPosition, blob.center));
            if (blob.color.supportsHuman) ++track.colorFrames;
            if (track.colorFrames >= 15) track.provisional = false;
            if (framesSinceStart > roomLearningFrames) {
                if ((track.movedMm >= 250.0f && blob.foregroundRatio >= 0.35f) || blob.foregroundRatio >= 0.5f) {
                    track.provisional = false;
                } else if (++track.framesProvisional > framesToProveProvisional) {
                    track.remove = true;
                    track.removeReason = "found at start-up but it never moved and is not in front of the room, so it is probably part of the room (furniture)";
                }
            }
        }
        track.framesInOpening = blob.inOpening ? track.framesInOpening + 1 : 0;
        if (track.framesInOpening > framesInOpeningToDrop) {
            track.remove = true;
            track.removeReason = "the blob it followed is farther than the surfaces on both of its sides (a doorway, window or opening), so it was not a person";
        }
    }
    const int edgeMarginPixels = std::max(4, frame.width / 25);

    for (size_t t = 0; t < tracks.size(); ++t) {
        if (trackMatched[t]) continue;

        Track& track = tracks[t];
        ++track.framesSinceSeen;

        const bool atImageEdge = track.minX <= edgeMarginPixels ||
                                 track.maxX >= frame.width - 1 - edgeMarginPixels;
        const int patience = atImageEdge ? framesToLosePersonAtEdge : framesToLosePerson;

        if (track.framesSinceSeen > patience) {
            track.remove = true;
            std::ostringstream why;
            why << "no blob matched this person for " << track.framesSinceSeen << " frames (limit "
                << patience << (atImageEdge ? ", they were at the image edge" : ", they were not at the image edge")
                << "). Last box x " << track.minX << ".." << track.maxX << " y " << track.minY << ".." << track.maxY
                << ", last size " << track.widthM << " x " << track.heightM << " m, depth " << track.z << " mm";
            track.removeReason = why.str();
            continue;
        }
        if (track.framesSinceSeen <= framesToPredict) {
            track.x += track.velocityX;
            track.y += track.velocityY;
            track.z += track.velocityZ;
        }
        track.velocityX *= velocityDamping;
        track.velocityY *= velocityDamping;
        track.velocityZ *= velocityDamping;
    }

    for (const Track& track : tracks) {
        if (track.remove) {
            FreePersonId(track.id);
            debugEvents.push_back({ false, track.id, track.removeReason });
        }
    }

    tracks.erase(std::remove_if(tracks.begin(), tracks.end(), [](const Track& track) {
        return track.remove;
    }), tracks.end());
}
bool HumanoidDetector::OverlapsKnownPerson(const Blob& blob) const {
    for (const Track& track : tracks) {
        if (FractionInside(blob.minX, blob.minY, blob.maxX, blob.maxY,
                           track.minX, track.minY, track.maxX, track.maxY) >= 0.5f) return true;
    }
    for (const CandidateInfo& info : candidates) {
        const Candidate& candidate = info.publicData;
        if (FractionInside(blob.minX, blob.minY, blob.maxX, blob.maxY,
                           candidate.minX, candidate.minY, candidate.maxX, candidate.maxY) >= 0.5f) return true;
    }
    return false;
}

void HumanoidDetector::UpdateCandidates(std::vector<Blob>& blobs) {
    if (ignoreMotionFrames > 0) --ignoreMotionFrames;
    for (FurnitureSpot& spot : furnitureSpots) --spot.framesLeft;
    furnitureSpots.erase(std::remove_if(furnitureSpots.begin(), furnitureSpots.end(),
                                        [](const FurnitureSpot& spot) { return spot.framesLeft <= 0; }), furnitureSpots.end());
    for (CandidateInfo& info : candidates) {
        Candidate& candidate = info.publicData;
        const Point3 lastPosition = { candidate.worldXmm, candidate.worldYmm, candidate.worldZmm };

        int bestBlob = -1;
        float bestDistance = 450.0f;

        for (size_t b = 0; b < blobs.size(); ++b) {
            if (blobs[b].used || !blobs[b].looksHuman) continue;

            const float distance = Distance(lastPosition, blobs[b].center);
            if (distance < bestDistance) {
                bestDistance = distance;
                bestBlob = static_cast<int>(b);
            }
        }

        if (bestBlob < 0) {
            ++candidate.framesMissed;
            continue;
        }

        const Blob& blob = blobs[static_cast<size_t>(bestBlob)];
        blobs[static_cast<size_t>(bestBlob)].used = true;

        candidate.minX = blob.minX;
        candidate.minY = blob.minY;
        candidate.maxX = blob.maxX;
        candidate.maxY = blob.maxY;
        candidate.centerX = (blob.minX + blob.maxX) * 0.5f;
        candidate.centerY = (blob.minY + blob.maxY) * 0.5f;
        candidate.depthMm = blob.center.z;
        candidate.worldXmm = blob.center.x;
        candidate.worldYmm = blob.center.y;
        candidate.worldZmm = blob.center.z;
        candidate.groundValid = blob.groundValid;
        candidate.bottomAboveGroundMm = blob.bottomAboveGroundMm;
        candidate.centerAboveGroundMm = blob.centerAboveGroundMm;
        candidate.topAboveGroundMm = blob.topAboveGroundMm;
        candidate.framesMissed = 0;
        ++candidate.framesSeen;

        info.heightM = blob.heightM;
        info.widthM = blob.widthM;
        info.head = blob.head;
        info.foregroundRatio = blob.foregroundRatio;
        info.lastColor = blob.color;
        if (blob.color.supportsHuman) ++info.colorFrames;
        if (blob.head.found) ++info.headFrames;
        if (ignoreMotionFrames > 0) {
            info.firstPosition = blob.center;
        } else {
            info.movedMm = std::max(info.movedMm, Distance(info.firstPosition, blob.center));
        }
    }

    candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [this](const CandidateInfo& info) {
        return info.publicData.framesMissed > candidateMaxMissedFrames;
    }), candidates.end());
    std::sort(candidates.begin(), candidates.end(), [](const CandidateInfo& a, const CandidateInfo& b) {
        const long areaA = static_cast<long>(a.publicData.maxX - a.publicData.minX) * (a.publicData.maxY - a.publicData.minY);
        const long areaB = static_cast<long>(b.publicData.maxX - b.publicData.minX) * (b.publicData.maxY - b.publicData.minY);
        return areaA > areaB;
    });

    for (auto it = candidates.begin(); it != candidates.end();) {
        bool insideTrack = false;
        for (const Track& track : tracks) {
            if (FractionInside(it->publicData.minX, it->publicData.minY, it->publicData.maxX, it->publicData.maxY,
                               track.minX, track.minY, track.maxX, track.maxY) >= 0.5f) {
                insideTrack = true;
                break;
            }
        }
        if (insideTrack) {
            it = candidates.erase(it);
            continue;
        }

        const bool seenLongEnough = it->publicData.framesSeen >= framesToConfirmPerson;
        const bool roomKnown = framesSinceStart > roomLearningFrames;
        const bool hasColorProof = it->colorFrames >= framesWithColorToConfirm &&
                                   it->colorFrames * 10 >= it->publicData.framesSeen * 6;
        const bool roomUnknownForConfirmation = !roomKnown && tracks.empty();
        const bool inFrontOfRoom = roomUnknownForConfirmation || it->foregroundRatio >= 0.35f;
        const bool hasHeadProof = it->headFrames >= framesWithHeadToConfirm &&
                                  it->headFrames * 2 >= it->publicData.framesSeen &&
                                  inFrontOfRoom;
        const bool hasMovementProof = it->movedMm >= movementToConfirmMm &&
                                      it->foregroundRatio >= 0.6f;

        const bool farCandidate = it->publicData.worldZmm > farNeedsMovementMm;
        const bool needsMovement = requireMovementToConfirm || farCandidate;
        if (!seenLongEnough || !(needsMovement ? hasMovementProof : (hasHeadProof || hasMovementProof))) {
            ++it;
            continue;
        }
        {
            bool nearFurniture = false;
            const Point3 where = { it->publicData.worldXmm, it->publicData.worldYmm, it->publicData.worldZmm };
            for (const FurnitureSpot& spot : furnitureSpots) {
                if (Distance(spot.position, where) < furnitureSpotRadiusMm) { nearFurniture = true; break; }
            }
            const bool moved = it->movedMm >= movementToConfirmMm && it->foregroundRatio >= 0.6f;
            const bool faceInFront = it->lastColor.reliable && it->lastColor.skinInHead >= faceSkinInHead && it->foregroundRatio >= 0.35f;
            if (nearFurniture && !moved && !faceInFront) {
                ++it;
                continue;
            }
        }

        const int id = ClaimPersonId();
        if (id < 0) break;

        const Candidate& candidate = it->publicData;
        Track track;
        track.id = id;
        track.x = candidate.worldXmm;
        track.y = candidate.worldYmm;
        track.z = candidate.worldZmm;
        track.heightM = it->heightM;
        track.widthM = it->widthM;
        track.minX = candidate.minX;
        track.minY = candidate.minY;
        track.maxX = candidate.maxX;
        track.maxY = candidate.maxY;
        track.bottomAboveGroundMm = candidate.bottomAboveGroundMm;
        track.centerAboveGroundMm = candidate.centerAboveGroundMm;
        track.topAboveGroundMm = candidate.topAboveGroundMm;
        track.groundValid = candidate.groundValid;
        track.head = it->head;
        track.hasShownHead = it->headFrames > 0;
        track.stillAnchor = { track.x, track.y, track.z };
        track.provisional = !roomKnown && !hasColorProof;
        track.colorFrames = it->colorFrames;
        track.startPosition = { track.x, track.y, track.z };
        tracks.push_back(track);

        std::ostringstream why;
        why << "seen " << it->publicData.framesSeen << " frames. Head proof " << (hasHeadProof ? "YES" : "no")
            << " (head found in " << it->headFrames << " of those frames, need " << framesWithHeadToConfirm << " and half of all)"
            << ". Movement proof " << (hasMovementProof ? "YES" : "no") << " (moved " << it->movedMm << " mm, need "
            << movementToConfirmMm << ")"
            << ". In front of room: " << it->foregroundRatio * 100.0f << "% of points" << (roomKnown ? "" : " (room still being learned)")
            << ". Color proof " << (hasColorProof ? "YES" : "no") << " ("
            << (!it->lastColor.available ? "no color picture" : (it->lastColor.reliable ? "reliable" : "NOT reliable: too dark or too bright"))
            << ", skin in head " << it->lastColor.skinInHead * 100.0f << "%, skin in body " << it->lastColor.skinInBody * 100.0f
            << "%, contrast " << it->lastColor.contrast << ", brightness " << it->lastColor.brightness
            << ", color support in " << it->colorFrames << " frames)"
            << ". Size " << it->widthM << " x " << it->heightM << " m"
            << ", depth " << candidate.worldZmm << " mm"
            << ", box x " << candidate.minX << ".." << candidate.maxX << " y " << candidate.minY << ".." << candidate.maxY
            << ", floor " << (candidate.groundValid ? "known" : "unknown");
        debugEvents.push_back({ true, id, why.str() });

        it = candidates.erase(it);
    }
    const int maxCandidates = maxPeople * 2;
    std::sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) {
        return a.cluster.pointIndices.size() > b.cluster.pointIndices.size();
    });

    for (Blob& blob : blobs) {
        if (blob.used) continue;

        if (!blob.looksHuman) {
            rejectedBlobs.push_back({ blob.reason, blob.minX, blob.minY, blob.maxX, blob.maxY });
            continue;
        }

        if (OverlapsKnownPerson(blob)) continue;
        if (static_cast<int>(tracks.size()) >= maxPeople) continue;
        if (static_cast<int>(candidates.size()) >= maxCandidates) continue;

        CandidateInfo info;
        Candidate& candidate = info.publicData;
        candidate.minX = blob.minX;
        candidate.minY = blob.minY;
        candidate.maxX = blob.maxX;
        candidate.maxY = blob.maxY;
        candidate.centerX = (blob.minX + blob.maxX) * 0.5f;
        candidate.centerY = (blob.minY + blob.maxY) * 0.5f;
        candidate.depthMm = blob.center.z;
        candidate.worldXmm = blob.center.x;
        candidate.worldYmm = blob.center.y;
        candidate.worldZmm = blob.center.z;
        candidate.groundValid = blob.groundValid;
        candidate.bottomAboveGroundMm = blob.bottomAboveGroundMm;
        candidate.centerAboveGroundMm = blob.centerAboveGroundMm;
        candidate.topAboveGroundMm = blob.topAboveGroundMm;
        candidate.framesSeen = 1;

        info.firstPosition = blob.center;
        info.heightM = blob.heightM;
        info.widthM = blob.widthM;
        info.head = blob.head;
        info.foregroundRatio = blob.foregroundRatio;
        info.lastColor = blob.color;
        info.colorFrames = blob.color.supportsHuman ? 1 : 0;
        info.headFrames = blob.head.found ? 1 : 0;
        candidates.push_back(info);
    }
}
void HumanoidDetector::UpdateBackground(const std::vector<Point>& points, const DepthFrame& frame,
                                        const SensorSettings& sensor) {
    const int step = std::max(1, sensor.pointStep);
    const int gridWidth = (frame.width + step - 1) / step;
    const int gridHeight = (frame.height + step - 1) / step;

    if (backgroundDepth.size() != static_cast<size_t>(gridWidth) * gridHeight) {
        backgroundDepth.assign(static_cast<size_t>(gridWidth) * gridHeight, 0.0f);
    }
    backgroundGridWidth = gridWidth;

    for (const Point& point : points) {
        float& roomDepth = backgroundDepth[static_cast<size_t>(point.y / step) * gridWidth + point.x / step];
        const float depth = point.position.z;

        if (depth >= roomDepth) {
            roomDepth = depth;
        } else {
            roomDepth += (depth - roomDepth) * backgroundFadeRate;
        }
    }
}

void HumanoidDetector::RebuildPublicCandidates() {
    publicCandidates.clear();
    for (const CandidateInfo& info : candidates) {
        publicCandidates.push_back(info.publicData);
    }
}
template <typename PointList>
static void FitPartGeometry(const PointList& points, const std::vector<int>& members,
                            HumanoidDetector::BodyPartInfo& info) {
    if (members.size() < 4) return;

    struct Fit {
        double mean[3] = { 0, 0, 0 };
        double axis[3] = { 0, 1, 0 };
        bool ok = false;
    };

    auto fit = [&](const std::vector<int>& indices) {
        Fit result;
        if (indices.size() < 4) return result;
        const double n = static_cast<double>(indices.size());
        for (const int index : indices) {
            const auto& p = points[static_cast<size_t>(index)].position;
            result.mean[0] += p.x; result.mean[1] += p.y; result.mean[2] += p.z;
        }
        for (double& value : result.mean) value /= n;

        double c[3][3] = {};
        for (const int index : indices) {
            const auto& p = points[static_cast<size_t>(index)].position;
            const double d[3] = { p.x - result.mean[0], p.y - result.mean[1], p.z - result.mean[2] };
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) c[i][j] += d[i] * d[j];
        }
        double v[3] = { 0.3, 0.9, 0.3 };
        for (int iteration = 0; iteration < 24; ++iteration) {
            double next[3] = {};
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) next[i] += c[i][j] * v[j];
            const double length = std::sqrt(next[0] * next[0] + next[1] * next[1] + next[2] * next[2]);
            if (length < 1e-9) return result;
            for (int i = 0; i < 3; ++i) v[i] = next[i] / length;
        }
        for (int i = 0; i < 3; ++i) result.axis[i] = v[i];
        result.ok = true;
        return result;
    };

    auto perpendicular = [&](const Fit& f, int index) {
        const auto& p = points[static_cast<size_t>(index)].position;
        const double d[3] = { p.x - f.mean[0], p.y - f.mean[1], p.z - f.mean[2] };
        const double t = d[0] * f.axis[0] + d[1] * f.axis[1] + d[2] * f.axis[2];
        return std::sqrt(std::max(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t, 0.0));
    };

    Fit first = fit(members);
    if (!first.ok) return;

    std::vector<int> kept;
    {
        std::vector<float> distances;
        distances.reserve(members.size());
        for (const int index : members) distances.push_back(static_cast<float>(perpendicular(first, index)));
        std::vector<float> sorted = distances;
        const float limit = std::max(90.0f, 3.0f * Percentile(sorted, 0.5f));
        for (size_t i = 0; i < members.size(); ++i) {
            if (distances[i] <= limit) kept.push_back(members[i]);
        }
    }
    if (kept.size() < 4 || kept.size() * 2 < members.size()) kept = members;
    const Fit second = kept.size() == members.size() ? first : fit(kept);
    const Fit& use = second.ok ? second : first;

    std::vector<float> along;
    along.reserve(kept.size());
    double perpendicularSquared = 0.0;
    for (const int index : kept) {
        const auto& p = points[static_cast<size_t>(index)].position;
        const double d[3] = { p.x - use.mean[0], p.y - use.mean[1], p.z - use.mean[2] };
        const double t = d[0] * use.axis[0] + d[1] * use.axis[1] + d[2] * use.axis[2];
        along.push_back(static_cast<float>(t));
        perpendicularSquared += d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t;
    }
    std::vector<float> sorted = along;
    const float low = Percentile(sorted, 0.04f);
    const float high = Percentile(sorted, 0.96f);
    const double n = static_cast<double>(kept.size());

    info.axis = { static_cast<float>(use.axis[0]), static_cast<float>(use.axis[1]), static_cast<float>(use.axis[2]) };
    info.endA = { static_cast<float>(use.mean[0] + use.axis[0] * low), static_cast<float>(use.mean[1] + use.axis[1] * low),
                  static_cast<float>(use.mean[2] + use.axis[2] * low) };
    info.endB = { static_cast<float>(use.mean[0] + use.axis[0] * high), static_cast<float>(use.mean[1] + use.axis[1] * high),
                  static_cast<float>(use.mean[2] + use.axis[2] * high) };
    info.length = high - low;
    info.radiusMm = static_cast<float>(std::sqrt(std::max(perpendicularSquared / n, 0.0)));
    info.centroid = { static_cast<float>(use.mean[0]), static_cast<float>(use.mean[1]), static_cast<float>(use.mean[2]) };
}

const char* HumanoidDetector::BodyPartName(BodyPart part) {
    switch (part) {
        case BodyPart::Head: return "Head";
        case BodyPart::Torso: return "Torso";
        case BodyPart::UpperArmL: return "UpperArmL";
        case BodyPart::LowerArmL: return "LowerArmL";
        case BodyPart::UpperArmR: return "UpperArmR";
        case BodyPart::LowerArmR: return "LowerArmR";
        case BodyPart::UpperLegL: return "UpperLegL";
        case BodyPart::LowerLegL: return "LowerLegL";
        case BodyPart::UpperLegR: return "UpperLegR";
        case BodyPart::LowerLegR: return "LowerLegR";
        default: return "None";
    }
}

void HumanoidDetector::SegmentBodies(const std::vector<Point>& points, const std::vector<Blob>& blobs,
                                     const DepthFrame& frame, const SensorSettings& sensor,
                                     BodySegmentation& result) {
    const size_t pixelCount = static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height);
    result.width = frame.width;
    result.height = frame.height;
    result.part.assign(pixelCount, 0);
    result.owner.assign(pixelCount, 0);
    result.shade.assign(pixelCount, 0);

    const SegmentationSettings& cfg = segmentation;
    const int step = std::max(1, sensor.pointStep);
    const bool floorUsable = floor.valid && std::fabs(floor.normal.x) <= cfg.maximumFloorSidewaysTilt;
    Point3 up = { 0.0f, -1.0f, 0.0f };
    if (floorUsable) up = floor.normal;
    const Point3 cameraForward = { 0.0f, 0.0f, 1.0f };
    const float along = Dot(cameraForward, up);
    Point3 forward = Normalize({ cameraForward.x - up.x * along,
                                 cameraForward.y - up.y * along,
                                 cameraForward.z - up.z * along });
    if (Length(forward) < 0.5f) forward = cameraForward;
    const Point3 right = Normalize(Cross(forward, up));

    constexpr size_t partCount = static_cast<size_t>(BodyPart::Count);

    std::vector<char> allowedToSegment(tracks.size(), 1);
    if (maxSegmentedBodies > 0) {
        std::vector<size_t> order;
        for (size_t i = 0; i < tracks.size(); ++i) {
            if (tracks[i].matchedBlob >= 0 && static_cast<size_t>(tracks[i].matchedBlob) < blobs.size()) order.push_back(i);
        }
        if (order.size() > static_cast<size_t>(maxSegmentedBodies)) {
            std::stable_sort(order.begin(), order.end(), [this](size_t a, size_t b) {
                if (tracks[a].framesAlive != tracks[b].framesAlive) return tracks[a].framesAlive > tracks[b].framesAlive;
                return tracks[a].id < tracks[b].id;
            });
            for (size_t k = static_cast<size_t>(maxSegmentedBodies); k < order.size(); ++k) allowedToSegment[order[k]] = 0;
        }
    }

    for (size_t trackIndex = 0; trackIndex < tracks.size(); ++trackIndex) {
        Track& track = tracks[trackIndex];
        if (!allowedToSegment[trackIndex]) continue;
        if (track.matchedBlob < 0 || static_cast<size_t>(track.matchedBlob) >= blobs.size()) continue;

        const Blob& blob = blobs[static_cast<size_t>(track.matchedBlob)];
        std::vector<int> indices = blob.cluster.pointIndices;
        size_t n = indices.size();
        if (static_cast<int>(n) < minimumPointCount) continue;
        const size_t bodyPointCount = n;
        auto heightOf = [&](const Point& point) {
            return floorUsable ? point.height : -point.position.y;
        };
        float groundOffset = 0.0f;
        if (!floorUsable) {
            std::vector<float> raw(n);
            for (size_t i = 0; i < n; ++i) raw[i] = heightOf(points[static_cast<size_t>(indices[i])]);
            groundOffset = Percentile(raw, 0.02f);
        }

        std::vector<float> lateral(n), ahead(n), height(n), depth(n);
        for (size_t i = 0; i < n; ++i) {
            const Point& point = points[static_cast<size_t>(indices[i])];
            lateral[i] = Dot(point.position, right);
            ahead[i] = Dot(point.position, forward);
            height[i] = heightOf(point) - groundOffset;
            depth[i] = point.position.z;
        }
        HeadBox head = blob.head.found ? blob.head : track.head;
        std::vector<float> headLateral, headAhead, headHeight;
        std::vector<Point3> headPositions;
        if (head.found) {
            for (size_t i = 0; i < n; ++i) {
                const Point& point = points[static_cast<size_t>(indices[i])];
                if (point.x >= head.minX - step && point.x <= head.maxX + step &&
                    point.y >= head.minY - step && point.y <= head.maxY + step) {
                    headLateral.push_back(lateral[i]);
                    headAhead.push_back(ahead[i]);
                    headHeight.push_back(height[i]);
                    headPositions.push_back(point.position);
                }
            }
        }
        if (headHeight.size() < 6 && track.lastHeadValid && track.framesSinceHeadPos <= 90) {
            std::vector<float> copy = height;
            const float top = Percentile(copy, 0.995f);
            std::vector<size_t> candidates;
            for (size_t i = 0; i < n; ++i) {
                if (height[i] < top - 200.0f) continue;
                if (Distance(points[static_cast<size_t>(indices[i])].position, track.lastHeadPos) > 150.0f) continue;
                candidates.push_back(i);
            }
            if (candidates.size() >= 25) {
                std::vector<float> xs, ys, zs;
                for (const size_t i : candidates) {
                    const Point3& q = points[static_cast<size_t>(indices[i])].position;
                    xs.push_back(q.x); ys.push_back(q.y); zs.push_back(q.z);
                }
                const Point3 middle = { Percentile(xs, 0.5f), Percentile(ys, 0.5f), Percentile(zs, 0.5f) };
                std::vector<float> keptLateral, keptAhead, keptHeight;
                std::vector<Point3> keptPositions;
                for (const size_t i : candidates) {
                    const Point3& q = points[static_cast<size_t>(indices[i])].position;
                    if (Distance(q, middle) > 120.0f) continue;
                    keptLateral.push_back(lateral[i]);
                    keptAhead.push_back(ahead[i]);
                    keptHeight.push_back(height[i]);
                    keptPositions.push_back(q);
                }
                const float extent = keptLateral.empty() ? 0.0f
                                     : *std::max_element(keptLateral.begin(), keptLateral.end()) - *std::min_element(keptLateral.begin(), keptLateral.end());
                const size_t needed = track.lastHeadCount > 0 ? static_cast<size_t>(0.5f * track.lastHeadCount) : 25;
                if (keptPositions.size() >= std::max<size_t>(25, needed) && extent >= 90.0f) {
                    headLateral = keptLateral; headAhead = keptAhead; headHeight = keptHeight; headPositions = keptPositions;
                }
            }
        }
        const bool headUsed = headHeight.size() >= 6;
        Point3 headCentroid = { 0, 0, 0 };
        if (headUsed) {
            for (const Point3& q : headPositions) { headCentroid.x += q.x; headCentroid.y += q.y; headCentroid.z += q.z; }
            const float count = static_cast<float>(headPositions.size());
            headCentroid = { headCentroid.x / count, headCentroid.y / count, headCentroid.z / count };
            track.lastHeadPos = headCentroid;
            track.lastHeadValid = true;
            track.framesSinceHeadPos = 0;
            if (head.found) track.lastHeadCount = track.lastHeadCount > 0 ? (track.lastHeadCount * 3 + static_cast<int>(headPositions.size())) / 4 : static_cast<int>(headPositions.size());
        } else {
            ++track.framesSinceHeadPos;
        }
        float airborneMm = 0.0f;
        if (floorUsable && headUsed) {
            std::vector<float> copy = height;
            const float bottom = Percentile(copy, 0.03f);
            std::vector<float> headCopy = headHeight;
            const float headTop = Percentile(headCopy, 0.98f);
            if (track.groundBottomMm <= 0.0f || bottom - track.groundBottomMm < 35.0f) {
                track.groundBottomMm = track.groundBottomMm > 0.0f ? track.groundBottomMm + (bottom - track.groundBottomMm) * 0.2f : std::max(bottom, 1.0f);
                track.groundHeadMm = track.groundHeadMm > 0.0f ? track.groundHeadMm + (headTop - track.groundHeadMm) * 0.2f : headTop;
            } else {
                const float lifted = bottom - track.groundBottomMm;
                const float rise = headTop - track.groundHeadMm;
                if (lifted < 800.0f && rise > 60.0f && rise > 0.25f * lifted && rise < 1.6f * lifted + 60.0f)
                    airborneMm = rise > 0.5f * lifted ? rise : 0.5f * (rise + lifted);
            }
        }
        if (airborneMm > 0.0f) {
            for (float& value : height) value -= airborneMm;
            for (float& value : headHeight) value -= airborneMm;
        }
        if (floorUsable && headUsed && airborneMm <= 0.0f && cfg.detectSitting) {
            float candidate = 0.0f;
            std::vector<float> headCopy = headHeight;
            const float top = Percentile(headCopy, 0.98f);
            if (top >= 950.0f && top <= 1650.0f) {
                std::vector<float> axisL, axisA;
                for (size_t i = 0; i < n; ++i) {
                    if (height[i] >= top - 640.0f && height[i] <= top - 300.0f) { axisL.push_back(lateral[i]); axisA.push_back(ahead[i]); }
                }
                if (axisL.size() >= 20) {
                    const float centreL = Percentile(axisL, 0.5f), centreA = Percentile(axisA, 0.5f);
                    std::map<std::pair<int, int>, std::pair<float, float>> cells;
                    for (size_t i = 0; i < n; ++i) {
                        if (height[i] < 250.0f || height[i] > 0.60f * top) continue;
                        const float dl = lateral[i] - centreL, da = ahead[i] - centreA;
                        const float d = std::sqrt(dl * dl + da * da);
                        if (d < 190.0f || d > 460.0f) continue;
                        const std::pair<int, int> key = { static_cast<int>(std::floor(lateral[i] / 40.0f)), static_cast<int>(std::floor(ahead[i] / 40.0f)) };
                        auto it = cells.find(key);
                        if (it == cells.end()) cells[key] = { height[i], height[i] };
                        else { it->second.first = std::min(it->second.first, height[i]); it->second.second = std::max(it->second.second, height[i]); }
                    }
                    std::vector<float> flatTops;
                    for (const auto& kv : cells) if (kv.second.second - kv.second.first <= 110.0f) flatTops.push_back(kv.second.second);
                    if (flatTops.size() >= 25 && flatTops.size() * 10 >= cells.size() * 6) {
                        std::vector<float> m = flatTops;
                        const float median = Percentile(m, 0.5f);
                        size_t near = 0;
                        for (const float v : flatTops) if (std::fabs(v - median) <= 60.0f) ++near;
                        if (near * 10 >= flatTops.size() * 7) {
                            const float hip = median - 70.0f;
                            const float standing = (top - hip) / 0.47f;
                            const float shift = 0.53f * standing - hip;
                            if (standing >= 1450.0f && standing <= 2100.0f && shift >= 150.0f && shift <= 600.0f) candidate = shift;
                        }
                    }
                }
            }
            if (candidate > 0.0f) {
                track.sitShiftMm = track.sitShiftMm > 0.0f ? track.sitShiftMm + 0.2f * (candidate - track.sitShiftMm) : candidate;
                track.sitMissed = 0;
            } else if (track.sitShiftMm > 0.0f && ++track.sitMissed > 25) {
                track.sitShiftMm = 0.0f;
                track.sitMissed = 0;
            }
            if (track.sitShiftMm > 0.0f) {
                airborneMm = -track.sitShiftMm;
                for (float& value : height) value += track.sitShiftMm;
                for (float& value : headHeight) value += track.sitShiftMm;
            }
        } else if (airborneMm > 0.0f || !cfg.detectSitting) {
            track.sitShiftMm = 0.0f;
        }
        float standingHeight;
        if (headUsed) {
            standingHeight = Percentile(headHeight, 0.98f);
        } else {
            std::vector<float> copy = height;
            standingHeight = Percentile(copy, 0.99f);
        }
        if (standingHeight < cfg.implausibleHeightBelowMm || standingHeight > cfg.implausibleHeightAboveMm) continue;
        if (track.planeRoughnessMm > 0.0f && track.planeRoughnessMm < minimumPlaneRoughnessMm) continue;
        bool blobTooShort = false;
        {
            if (track.bodyHeightMm <= 0.0f) {
                track.bodyHeightMm = standingHeight;
                track.bodyHeightDisagree = 0;
            } else if (!headUsed && standingHeight < 0.75f * track.bodyHeightMm && ++track.bodyHeightDisagree <= 60) {
                blobTooShort = true;
            } else {
                const float memory = track.bodyHeightMm;
                const float change = standingHeight - memory;
                if (headUsed) {
                    if (std::fabs(change) > 0.12f * memory) {
                        if (++track.bodyHeightDisagree > 20) { track.bodyHeightMm = standingHeight; track.bodyHeightDisagree = 0; }
                    } else {
                        track.bodyHeightDisagree = 0;
                        track.bodyHeightMm = memory + change * 0.15f;
                    }
                } else if (change > 0.03f * memory) {
                    if (++track.bodyHeightDisagree > 60) { track.bodyHeightMm = standingHeight; track.bodyHeightDisagree = 0; }
                } else {
                    track.bodyHeightDisagree = 0;
                    track.bodyHeightMm = memory + change * 0.05f;
                }
            }
            standingHeight = track.bodyHeightMm;
        }
        if (blobTooShort) continue;

        standingHeight = std::clamp(standingHeight, cfg.minimumHeightMm, cfg.maximumHeightMm);
        const float H = standingHeight;
        std::vector<float> torsoLateralSamples, torsoAheadSamples;
        for (size_t i = 0; i < n; ++i) {
            if (height[i] >= 0.55f * H && height[i] <= 0.78f * H) {
                torsoLateralSamples.push_back(lateral[i]);
                torsoAheadSamples.push_back(ahead[i]);
            }
        }
        if (torsoLateralSamples.size() < 12) {
            torsoLateralSamples.clear();
            torsoAheadSamples.clear();
            for (size_t i = 0; i < n; ++i) {
                if (height[i] >= 0.40f * H && height[i] <= 0.90f * H) {
                    torsoLateralSamples.push_back(lateral[i]);
                    torsoAheadSamples.push_back(ahead[i]);
                }
            }
        }
        if (torsoLateralSamples.size() < 12) {
            torsoLateralSamples = lateral;
            torsoAheadSamples = ahead;
        }
        float windowShare = 1.0f;
        std::vector<float> lateralForWindow = torsoLateralSamples;
        const float axisLateral = DensestWindowCenter(lateralForWindow, 0.27f * H, &windowShare);
        float axisAhead;
        {
            std::vector<float> aheadInside;
            for (size_t i = 0; i < torsoLateralSamples.size(); ++i) {
                if (std::fabs(torsoLateralSamples[i] - axisLateral) <= 0.135f * H) aheadInside.push_back(torsoAheadSamples[i]);
            }
            axisAhead = aheadInside.size() >= 8 ? Percentile(aheadInside, 0.5f) : Percentile(torsoAheadSamples, 0.5f);
        }

        {
            std::vector<float> widthSamples = torsoLateralSamples;
            const float bodyWidth = Percentile(widthSamples, 0.97f) - Percentile(torsoLateralSamples, 0.03f);
            if (bodyWidth > cfg.maximumBodyWidth * H && windowShare < 0.5f) continue;
        }

        const float headLateralCenter = headUsed ? Percentile(headLateral, 0.5f) : axisLateral;
        const float headAheadCenter = headUsed ? Percentile(headAhead, 0.5f) : axisAhead;
        const float headBottom = H - std::clamp(cfg.headLength * H, 190.0f, 260.0f);
        float headHalfWidth = cfg.headHalfWidth * H;
        if (head.found) headHalfWidth = std::max(headHalfWidth, head.widthM * 500.0f + 25.0f);
        {
            const float reach = (cfg.upperArmLength + cfg.lowerArmLength) * H * cfg.armAdoptReachScale;
            const float shoulderLateral[2] = { axisLateral - cfg.shoulderHalfSpan * H, axisLateral + cfg.shoulderHalfSpan * H };
            const float shoulderUp = cfg.shoulderHeight * H;

            for (size_t b = 0; b < blobs.size(); ++b) {
                if (static_cast<int>(b) == track.matchedBlob || blobs[b].used) continue;
                const std::vector<int>& other = blobs[b].cluster.pointIndices;
                if (other.size() < 10 || other.size() > bodyPointCount) continue;

                size_t inside = 0;
                for (const int index : other) {
                    const Point& point = points[static_cast<size_t>(index)];
                    const float l = Dot(point.position, right);
                    const float a = Dot(point.position, forward);
                    const float h = heightOf(point) - groundOffset;
                    for (int side = 0; side < 2; ++side) {
                        const float dl = l - shoulderLateral[side];
                        const float dh = h - shoulderUp;
                        const float da = a - axisAhead;
                        if (std::sqrt(dl * dl + dh * dh + da * da) <= reach) { ++inside; break; }
                    }
                }
                if (static_cast<float>(inside) < cfg.armAdoptMinimumInside * static_cast<float>(other.size())) continue;

                for (const int index : other) {
                    const Point& point = points[static_cast<size_t>(index)];
                    indices.push_back(index);
                    lateral.push_back(Dot(point.position, right));
                    ahead.push_back(Dot(point.position, forward));
                    height.push_back(heightOf(point) - groundOffset);
                    depth.push_back(point.position.z);
                }
            }
            n = indices.size();
        }
        std::vector<uint8_t> parts(n, static_cast<uint8_t>(BodyPart::None));
        std::vector<uint8_t> isLeg(n, 0);
        std::vector<float> legLateral;

        for (size_t i = 0; i < n; ++i) {
            const float h = height[i];
            const float sideways = lateral[i] - axisLateral;
            bool inHead = h >= headBottom &&
                          std::fabs(lateral[i] - headLateralCenter) <= headHalfWidth &&
                          std::fabs(ahead[i] - headAheadCenter) <= cfg.headHalfDepthMm;
            if (!inHead && headUsed) inHead = Distance(points[static_cast<size_t>(indices[i])].position, headCentroid) <= 105.0f;
            if (inHead) {
                parts[i] = static_cast<uint8_t>(BodyPart::Head);
                continue;
            }
            const float shoulderT = std::clamp((h / H - cfg.crotchHeight) / (cfg.shoulderHeight - cfg.crotchHeight), 0.0f, 1.0f);
            const float torsoHalfWidth = (cfg.torsoHalfWidthHips +
                (cfg.torsoHalfWidthShoulders - cfg.torsoHalfWidthHips) * shoulderT + cfg.torsoMargin) * H;

            bool arm = false;
            if (h >= cfg.lowestArmHeight * H) {
                if (std::fabs(sideways) > torsoHalfWidth) {
                    arm = true;
                } else if (h >= cfg.crotchHeight * H && h <= 0.88f * H &&
                           ahead[i] < axisAhead - cfg.armInFrontMm) {
                    arm = true;
                }
            }

            if (arm) {
                const bool imageLeft = sideways < 0.0f;
                const float shoulderSide = imageLeft ? -1.0f : 1.0f;
                const float dl = lateral[i] - (axisLateral + shoulderSide * cfg.shoulderHalfSpan * H);
                const float dh = h - cfg.shoulderHeight * H;
                const float da = ahead[i] - axisAhead;
                const bool upper = std::sqrt(dl * dl + dh * dh + da * da) <= cfg.upperArmLength * H;
                parts[i] = static_cast<uint8_t>(imageLeft ? (upper ? BodyPart::UpperArmL : BodyPart::LowerArmL)
                                                          : (upper ? BodyPart::UpperArmR : BodyPart::LowerArmR));
            } else if (h >= cfg.crotchHeight * H) {
                parts[i] = static_cast<uint8_t>(BodyPart::Torso);
            } else {
                isLeg[i] = 1;
                legLateral.push_back(lateral[i]);
            }
        }
        {
            auto isArmPart = [](uint8_t part) {
                return part >= static_cast<uint8_t>(BodyPart::UpperArmL) && part <= static_cast<uint8_t>(BodyPart::LowerArmR);
            };
            const int gridWidth = (frame.width + step - 1) / step;
            const int gridHeight = (frame.height + step - 1) / step;
            std::vector<int> cell(static_cast<size_t>(gridWidth) * gridHeight, -1);
            for (size_t i = 0; i < n; ++i) {
                if (!isArmPart(parts[i])) continue;
                const Point& point = points[static_cast<size_t>(indices[i])];
                cell[static_cast<size_t>(point.y / step) * gridWidth + point.x / step] = static_cast<int>(i);
            }

            const float shoulderLateral[2] = { axisLateral - cfg.shoulderHalfSpan * H, axisLateral + cfg.shoulderHalfSpan * H };
            const float shoulderUp = cfg.shoulderHeight * H;
            const float rootRadius = cfg.armRootRadius * H;
            std::vector<char> visited(n, 0);
            std::vector<size_t> component;
            std::vector<size_t> stack;

            for (size_t start = 0; start < n; ++start) {
                if (!isArmPart(parts[start]) || visited[start]) continue;

                component.clear();
                stack.clear();
                stack.push_back(start);
                visited[start] = 1;
                bool rooted = false;
                while (!stack.empty()) {
                    const size_t current = stack.back();
                    stack.pop_back();
                    component.push_back(current);
                    if (current >= bodyPointCount) rooted = true;

                    for (int side = 0; side < 2 && !rooted; ++side) {
                        const float dl = lateral[current] - shoulderLateral[side];
                        const float dh = height[current] - shoulderUp;
                        const float da = ahead[current] - axisAhead;
                        if (std::sqrt(dl * dl + dh * dh + da * da) <= rootRadius) rooted = true;
                    }

                    const Point& point = points[static_cast<size_t>(indices[current])];
                    const int gx = point.x / step;
                    const int gy = point.y / step;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nx = gx + dx, ny = gy + dy;
                            if (nx < 0 || ny < 0 || nx >= gridWidth || ny >= gridHeight) continue;
                            const int neighbour = cell[static_cast<size_t>(ny) * gridWidth + nx];
                            if (neighbour < 0 || visited[static_cast<size_t>(neighbour)]) continue;
                            if (std::fabs(depth[static_cast<size_t>(neighbour)] - depth[current]) > cfg.armLinkDepthMm) continue;
                            visited[static_cast<size_t>(neighbour)] = 1;
                            stack.push_back(static_cast<size_t>(neighbour));
                        }
                    }
                }

                if (rooted) continue;
                for (const size_t i : component) {
                    if (height[i] >= cfg.crotchHeight * H) {
                        parts[i] = static_cast<uint8_t>(BodyPart::Torso);
                    } else {
                        parts[i] = static_cast<uint8_t>(BodyPart::None);
                        isLeg[i] = 1;
                        legLateral.push_back(lateral[i]);
                    }
                }
            }
        }
        float legSplit = axisLateral;
        if (legLateral.size() >= 20) {
            std::vector<float> copy = legLateral;
            float c0 = Percentile(copy, 0.2f);
            float c1 = Percentile(copy, 0.8f);
            size_t count0 = 0;
            size_t count1 = 0;
            for (int iteration = 0; iteration < 8; ++iteration) {
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                count0 = count1 = 0;
                for (const float value : legLateral) {
                    if (std::fabs(value - c0) <= std::fabs(value - c1)) { sum0 += value; ++count0; }
                    else { sum1 += value; ++count1; }
                }
                if (count0 == 0 || count1 == 0) break;
                c0 = sum0 / static_cast<float>(count0);
                c1 = sum1 / static_cast<float>(count1);
            }
            const float minimumShare = 0.12f * static_cast<float>(legLateral.size());
            if (c1 - c0 >= 0.07f * H && static_cast<float>(count0) >= minimumShare &&
                static_cast<float>(count1) >= minimumShare) {
                legSplit = (c0 + c1) * 0.5f;
            }
        }

        for (size_t i = 0; i < n; ++i) {
            if (!isLeg[i]) continue;
            const bool imageLeft = lateral[i] < legSplit;
            const float hipSide = imageLeft ? -1.0f : 1.0f;
            const float dl = lateral[i] - (axisLateral + hipSide * cfg.hipHalfSpan * H);
            const float dh = height[i] - cfg.hipHeight * H;
            const float da = ahead[i] - axisAhead;
            const bool upper = std::sqrt(dl * dl + dh * dh + da * da) <= cfg.upperLegLength * H;
            parts[i] = static_cast<uint8_t>(imageLeft ? (upper ? BodyPart::UpperLegL : BodyPart::LowerLegL)
                                                      : (upper ? BodyPart::UpperLegR : BodyPart::LowerLegR));
        }
        std::vector<float> depthCopy = depth;
        const float nearMm = Percentile(depthCopy, 0.02f);
        const float farMm = std::max(Percentile(depthCopy, 0.98f), nearMm + 200.0f);

        SegmentedPerson person;
        person.id = track.id;
        person.heightMm = H;
        person.airborneMm = airborneMm;
        person.headUsed = headUsed;
        person.nearMm = nearMm;
        person.farMm = farMm;

        struct Sum { double x = 0, y = 0, z = 0, px = 0, py = 0; int count = 0; };
        std::array<Sum, partCount> sums;
        std::array<std::vector<int>, partCount> members;
        for (size_t i = 0; i < n; ++i) {
            const Point& point = points[static_cast<size_t>(indices[i])];
            const size_t partIndex = parts[i];
            if (partIndex == 0) continue;

            members[partIndex].push_back(indices[i]);
            Sum& sum = sums[partIndex];
            sum.x += point.position.x;
            sum.y += point.position.y;
            sum.z += point.position.z;
            sum.px += point.x;
            sum.py += point.y;
            ++sum.count;

            const float depthM = point.position.z / 1000.0f;
            const float tolerance = cfg.edgeToleranceScale *
                                    (sensor.joinBaseMm + sensor.joinGrowthMm * Square(depthM));

            for (int y = point.y; y < std::min(point.y + step, frame.height); ++y) {
                for (int x = point.x; x < std::min(point.x + step, frame.width); ++x) {
                    const size_t pixel = static_cast<size_t>(y) * frame.width + x;
                    if (result.part[pixel] != 0) continue;

                    const float d = frame.data[pixel];
                    if (!(d > 0.0f) || std::fabs(d - point.position.z) > tolerance) continue;

                    const float t = std::clamp((d - nearMm) / (farMm - nearMm), 0.0f, 1.0f);
                    result.part[pixel] = static_cast<uint8_t>(partIndex);
                    result.owner[pixel] = static_cast<uint8_t>(std::min(track.id + 1, 255));
                    result.shade[pixel] = static_cast<uint8_t>(std::lround(255.0f * (1.0f - t)));
                }
            }
        }

        for (size_t partIndex = 1; partIndex < partCount; ++partIndex) {
            const Sum& sum = sums[partIndex];
            BodyPartInfo& info = person.parts[partIndex];
            info.pointCount = sum.count;
            if (sum.count < 4) continue;

            const double count = static_cast<double>(sum.count);
            info.valid = true;
            info.centroid = { static_cast<float>(sum.x / count), static_cast<float>(sum.y / count),
                              static_cast<float>(sum.z / count) };
            info.pixelX = static_cast<float>(sum.px / count);
            info.pixelY = static_cast<float>(sum.py / count);
            FitPartGeometry(points, members[partIndex], info);
        }

        person.right = right;
        person.forward = forward;
        person.up = up;
        person.floorUsed = floorUsable;
        {
            const Point& first = points[static_cast<size_t>(indices[0])];
            person.heightOffset = (heightOf(first) - groundOffset) - Dot(up, first.position);
        }
        {
            double n2 = 0.0, meanL = 0.0, meanA = 0.0;
            std::vector<size_t> chest;
            for (size_t i = 0; i < n; ++i) {
                if (parts[i] != static_cast<uint8_t>(BodyPart::Torso)) continue;
                if (height[i] < 0.55f * H || height[i] > 0.82f * H) continue;
                chest.push_back(i);
                meanL += lateral[i];
                meanA += ahead[i];
            }
            if (cfg.chestDepthTrimMm > 0.0f && chest.size() >= 80) {
                std::vector<float> depths;
                depths.reserve(chest.size());
                for (const size_t i : chest) depths.push_back(static_cast<float>(ahead[i]));
                std::nth_element(depths.begin(), depths.begin() + static_cast<std::ptrdiff_t>(depths.size() / 2), depths.end());
                const float median = depths[depths.size() / 2];
                std::vector<size_t> kept;
                kept.reserve(chest.size());
                for (const size_t i : chest) if (std::fabs(static_cast<float>(ahead[i]) - median) <= cfg.chestDepthTrimMm) kept.push_back(i);
                if (kept.size() >= 40 && kept.size() < chest.size()) {
                    chest.swap(kept);
                    meanL = 0.0; meanA = 0.0;
                    for (const size_t i : chest) { meanL += lateral[i]; meanA += ahead[i]; }
                }
            }
            n2 = static_cast<double>(chest.size());
            if (chest.size() >= 40) {
                meanL /= n2;
                meanA /= n2;
                double vll = 0.0, vaa = 0.0, vla = 0.0;
                for (const size_t i : chest) {
                    const double dl = lateral[i] - meanL;
                    const double da = ahead[i] - meanA;
                    vll += dl * dl; vaa += da * da; vla += dl * da;
                }
                vll /= n2; vaa /= n2; vla /= n2;
                if (cfg.compensateChestPitch) {
                    double meanH = 0.0;
                    for (const size_t i : chest) meanH += height[i];
                    meanH /= n2;
                    double vhh = 0.0, vha = 0.0, vhl = 0.0;
                    for (const size_t i : chest) {
                        const double dh = height[i] - meanH;
                        vhh += dh * dh;
                        vha += dh * (ahead[i] - meanA);
                        vhl += dh * (lateral[i] - meanL);
                    }
                    vhh /= n2; vha /= n2; vhl /= n2;
                    if (vhh > 1.0) {
                        const double slopeA = vha / vhh, slopeL = vhl / vhh;
                        vaa = std::max(0.0, vaa - slopeA * vha);
                        vla = vla - slopeA * vhl;
                        vll = std::max(0.0, vll - slopeL * vhl);
                    }
                }
                const double angle = 0.5 * std::atan2(2.0 * vla, vll - vaa);
                const double root = std::sqrt((vll - vaa) * (vll - vaa) + 4.0 * vla * vla);
                person.shoulderLineDegrees = static_cast<float>(angle * 180.0 / 3.14159265358979323846);
                person.shoulderLineConfidence = static_cast<float>(root / std::max(vll + vaa, 1e-6));
            }
        }

        result.people.push_back(std::move(person));
    }
}

void HumanoidDetector::PublishTracks() {
    publishedPeople.clear();
    publishedPeople.reserve(tracks.size());

    for (Track& track : tracks) {
        TrackedPerson person;
        person.id = track.id;
        person.minX = track.minX;
        person.minY = track.minY;
        person.maxX = track.maxX;
        person.maxY = track.maxY;
        person.centerX = (track.minX + track.maxX) * 0.5f;
        person.centerY = (track.minY + track.maxY) * 0.5f;
        person.depthMm = track.z;
        person.bottomAboveGroundMm = track.bottomAboveGroundMm;
        person.centerAboveGroundMm = track.centerAboveGroundMm;
        person.topAboveGroundMm = track.topAboveGroundMm;
        person.suspectedFurniture = track.framesAlive > 60 && !(track.framesSinceFace < faceMemoryFrames) &&
                                    ((track.localisedFrames > 60 && track.skinHeadAverage < 0.10f) || (track.maxForeground < backgroundForegroundMax && track.localisedFrames > 45));
        person.groundValid = track.groundValid;
        person.head = track.head;
        person.framesSinceSeen = track.framesSinceSeen;
        person.justFound = track.framesAlive == 0;
        publishedPeople.push_back(person);

        ++track.framesAlive;
    }
}

const std::vector<HumanoidDetector::TrackedPerson>& HumanoidDetector::Update(const DepthFrame& frame) {
    rejectedBlobs.clear();
#ifdef ONLYKINECT_TRACE
    struct Stage { int points = 0, clustersFound = 0, clustersAfterOversized = 0, clustersAfterHeads = 0, clustersBigEnough = 0, clustersAfterSplit = 0, blobs = 0; bool earlyReturn = false; } stage;
    TraceJson blobTrace;
    struct DetectorTraceFinish {
        HumanoidDetector& d; const DepthFrame& frame; Stage& stage; TraceJson& blobTrace;
        ~DetectorTraceFinish() {
            if (!d.traceEnabled) return;
            static const char* reasons[] = { "TooSmall", "TooNarrow", "TooWide", "TooTall", "TooDeep", "TooSparse", "TooCloseToEdge", "PoorBodyShape", "TooFarFromFloor", "TooFarAway", "Opening" };
            TraceJson j;
            j.BeginObject();
            j.Int("frame", static_cast<long long>(d.framesSinceStart)); j.Int("width", frame.width); j.Int("height", frame.height); j.Bool("kinectV2", frame.isKinectV2); j.Bool("earlyReturn", stage.earlyReturn);
            j.BeginObject("floorAndRoom");
            j.Bool("floorValid", d.floor.valid); j.Vec("floorNormal", d.floor.normal, 3); j.Num("floorDistanceMm", d.floor.distance, 1); j.Bool("floorNeedsFreshStart", d.floorNeedsFreshStart);
            j.Int("framesSinceFloorUpdate", d.framesSinceFloorUpdate); j.Int("floorDisagreeCount", d.floorDisagreeCount); j.Int("floorHoldFrames", d.floorHoldFrames);
            j.Int("framesSinceStartOrCameraMove", d.framesSinceStart); j.Int("roomLearningFrames", d.roomLearningFrames); j.Int("ignoreMotionFrames", d.ignoreMotionFrames);
            size_t known = 0; for (float v : d.backgroundDepth) if (v > 0.0f) ++known;
            j.Num("roomModelKnownShare", d.backgroundDepth.empty() ? 0.0 : static_cast<double>(known) / d.backgroundDepth.size(), 3);
            j.Int("walls", static_cast<long long>(d.walls.size())); j.Int("furnitureSpots", static_cast<long long>(d.furnitureSpots.size()));
            j.Int("cameraMovedCount", static_cast<long long>(d.cameraMovedCount)); j.Int("cameraUnknownMoves", static_cast<long long>(d.cameraUnknownMoveCount)); j.Int("cameraTiltTotalCentidegrees", d.cameraTiltTotalCentidegrees);
            j.EndObject();
            j.BeginObject("stages[how many things survive each step]");
            j.Int("points", stage.points); j.Int("clustersFound", stage.clustersFound); j.Int("afterOversizedSplit", stage.clustersAfterOversized); j.Int("afterHeadAttach", stage.clustersAfterHeads);
            j.Int("bigEnough(minimumPointCount)", stage.clustersBigEnough); j.Int("afterWideSplit", stage.clustersAfterSplit); j.Int("blobs", stage.blobs); j.Int("minimumPointCount", d.minimumPointCount);
            j.EndObject();
            j.Raw("blobs", blobTrace.Empty() ? std::string("[]") : [&]{ blobTrace.EndArray(); return blobTrace.Take(); }());
            j.BeginArray("rejectedBlobs");
            for (const RejectedBlob& r : d.rejectedBlobs) { j.BeginObject(); j.Str("reason", reasons[std::min(10, static_cast<int>(r.reason))]); j.Int("minX", r.minX); j.Int("minY", r.minY); j.Int("maxX", r.maxX); j.Int("maxY", r.maxY); j.EndObject(); }
            j.EndArray();
            j.BeginArray("candidates[seen but not yet confirmed as people]");
            for (const CandidateInfo& c : d.candidates) {
                j.BeginObject(); j.Int("framesSeen", c.publicData.framesSeen); j.Int("framesMissed", c.publicData.framesMissed); j.Int("headFrames", c.headFrames); j.Int("colourFrames", c.colorFrames);
                j.Num("foregroundRatio", c.foregroundRatio, 3); j.Num("movedMm", c.movedMm, 0); j.Num("heightM", c.heightM, 2); j.Num("widthM", c.widthM, 2); j.Num("depthMm", c.publicData.depthMm, 0);
                j.Int("minX", c.publicData.minX); j.Int("minY", c.publicData.minY); j.Int("maxX", c.publicData.maxX); j.Int("maxY", c.publicData.maxY); j.EndObject();
            }
            j.EndArray();
            j.BeginArray("tracks");
            for (const Track& t : d.tracks) {
                j.BeginObject(); j.Int("id", t.id); j.Bool("provisional", t.provisional); j.Int("framesAlive", t.framesAlive); j.Int("framesSinceSeen", t.framesSinceSeen); j.Int("framesProvisional", t.framesProvisional);
                j.Num("x", t.x, 0); j.Num("y", t.y, 0); j.Num("z", t.z, 0); j.Num("heightM", t.heightM, 2); j.Num("movedMm", t.movedMm, 0); j.Num("maxForeground", t.maxForeground, 3);
                j.Int("framesSinceHead", t.framesSinceHead); j.Bool("hasShownHead", t.hasShownHead); j.Int("framesStill", t.framesStill); j.Int("localisedFrames", t.localisedFrames);
                j.Num("skinHeadAverage", t.skinHeadAverage, 3); j.Int("framesSinceFace", t.framesSinceFace); j.Num("wanderDevMm", t.wanderDev, 0); j.Int("matchedBlob", t.matchedBlob);
                j.Bool("remove", t.remove); j.Str("removeReason", t.removeReason.c_str());
                j.Int("minX", t.minX); j.Int("minY", t.minY); j.Int("maxX", t.maxX); j.Int("maxY", t.maxY); j.EndObject();
            }
            j.EndArray();
            j.BeginArray("published[people handed to the application]");
            for (const TrackedPerson& p : d.publishedPeople) { j.BeginObject(); j.Int("id", p.id); j.Int("minX", p.minX); j.Int("minY", p.minY); j.Int("maxX", p.maxX); j.Int("maxY", p.maxY); j.Num("depthMm", p.depthMm, 0); j.Bool("suspectedFurniture", p.suspectedFurniture); j.EndObject(); }
            j.EndArray();
            j.BeginArray("events[found / lost with the reason]");
            for (const DebugEvent& e : d.debugEvents) { j.BeginObject(); j.Bool("found", e.found); j.Int("id", e.id); j.Str("reason", e.reason.c_str()); j.EndObject(); }
            j.EndArray();
            j.EndObject();
            d.traceText = j.Take();
        }
    } detectorTraceFinish{ *this, frame, stage, blobTrace };
#endif

    const size_t expectedSize = static_cast<size_t>(std::max(0, frame.width)) *
                                static_cast<size_t>(std::max(0, frame.height));
    if (expectedSize == 0 || frame.data.size() < expectedSize) {
        lastPointCloud.clear();
        latestSegmentation.reset();
#ifdef ONLYKINECT_TRACE
        stage.earlyReturn = true;
#endif
        return publishedPeople;
    }

    const SensorSettings& sensor = frame.isKinectV2 ? v2 : v1;
    const CameraModel camera = GetCameraModel(frame);

    std::vector<Point> points = BuildPointCloud(frame, camera, sensor);
    UpdateFloor(points, frame, sensor);
    ApplyFloor(points, sensor);
    UpdateWalls(points, frame, sensor);
    ApplyWalls(points, sensor);
    ++framesSinceStart;
    TRACE_LOCAL(stage.points = static_cast<int>(points.size()));

    lastPointCloud.clear();
    lastPointCloud.reserve(points.size());
    for (const Point& point : points) {
        lastPointCloud.push_back(point.position);
    }

    std::vector<Cluster> clusters = FindClusters(points, frame, sensor);
    TRACE_LOCAL(stage.clustersFound = static_cast<int>(clusters.size()));
    clusters = SeparateOversized(std::move(clusters), points, frame, sensor);
    TRACE_LOCAL(stage.clustersAfterOversized = static_cast<int>(clusters.size()));
    clusters = AttachHeads(std::move(clusters), points);
    TRACE_LOCAL(stage.clustersAfterHeads = static_cast<int>(clusters.size()));
    clusters.erase(std::remove_if(clusters.begin(), clusters.end(), [this](const Cluster& cluster) {
        return static_cast<int>(cluster.pointIndices.size()) < minimumPointCount;
    }), clusters.end());
    TRACE_LOCAL(stage.clustersBigEnough = static_cast<int>(clusters.size()));
    clusters = SplitWideClusters(clusters, points);
    TRACE_LOCAL(stage.clustersAfterSplit = static_cast<int>(clusters.size()));

    std::vector<Blob> blobs = MeasureBlobs(clusters, points, frame, sensor);
    TRACE_LOCAL(stage.blobs = static_cast<int>(blobs.size()));

    MatchTracks(blobs, frame);
#ifdef ONLYKINECT_TRACE
    if (traceEnabled) {
        static const char* reasons[] = { "TooSmall", "TooNarrow", "TooWide", "TooTall", "TooDeep", "TooSparse", "TooCloseToEdge", "PoorBodyShape", "TooFarFromFloor", "TooFarAway", "Opening" };
        blobTrace.BeginArray();
        for (const Blob& b : blobs) {
            blobTrace.BeginObject(); blobTrace.Int("points", static_cast<long long>(b.cluster.pointIndices.size())); blobTrace.Int("minX", b.minX); blobTrace.Int("minY", b.minY); blobTrace.Int("maxX", b.maxX); blobTrace.Int("maxY", b.maxY);
            blobTrace.Vec("centerMm", b.center, 0); blobTrace.Num("widthM", b.widthM, 2); blobTrace.Num("heightM", b.heightM, 2); blobTrace.Num("depthM", b.depthM, 2); blobTrace.Num("fillRatio", b.fillRatio, 3); blobTrace.Num("coreFillRatio", b.coreFillRatio, 3);
            blobTrace.Num("planeRoughnessMm", b.planeRoughnessMm, 1); blobTrace.Num("foregroundRatio", b.foregroundRatio, 3); blobTrace.Bool("inOpening", b.inOpening); blobTrace.Bool("groundValid", b.groundValid); blobTrace.Num("topAboveGroundMm", b.topAboveGroundMm, 0);
            blobTrace.Bool("looksHuman", b.looksHuman); blobTrace.Str("reasonIfNot", reasons[std::min(10, static_cast<int>(b.reason))]); blobTrace.Bool("usedByATrack", b.used); blobTrace.EndObject();
        }
    }
#endif
    std::shared_ptr<BodySegmentation> bodies;
    if (segmentBodies) {
        bodies = std::make_shared<BodySegmentation>();
        SegmentBodies(points, blobs, frame, sensor, *bodies);
    }

    UpdateCandidates(blobs);
    UpdateBackground(points, frame, sensor);
    latestSegmentation = std::move(bodies);

    RebuildPublicCandidates();
    PublishTracks();
    return publishedPeople;
}

void HumanoidDetector::ResetTracking() {
    debugEvents.clear();
    framesSinceStart = 0;
    furnitureSpots.clear();
    tracks.clear();
    candidates.clear();
    publicCandidates.clear();
    publishedPeople.clear();
    rejectedBlobs.clear();
    lastPointCloud.clear();
    latestSegmentation.reset();

    for (bool& inUse : personIdInUse) {
        inUse = false;
    }
}

void HumanoidDetector::OnCameraTilted(float pitchDeltaDegrees) {
    const int centidegrees = static_cast<int>(std::lround(pitchDeltaDegrees * 100.0f));
    if (centidegrees == 0) return;
    const bool keepFloor = floor.valid && !floorNeedsFreshStart;
    cameraTiltTotalCentidegrees += centidegrees;
    ForgetRoomAfterCameraMove();
    if (!keepFloor) {
        floorNeedsFreshStart = true;
        floorHoldFrames = 0;
        return;
    }
    const float delta = DegreesToRadians(static_cast<float>(centidegrees) * 0.01f);
    const float c = std::cos(delta), s = std::sin(delta);
    const Point3 n = floor.normal;
    floor.normal = Normalize(Point3{ n.x, n.y * c + n.z * s, -n.y * s + n.z * c });
    floorNeedsFreshStart = false;
    floorHoldFrames = floorHoldAfterTiltFrames;
    framesSinceFloorUpdate = floorUpdateIntervalFrames;
}

void HumanoidDetector::OnCameraMoved() {
    ++cameraUnknownMoveCount;
    ForgetRoomAfterCameraMove();
    floorNeedsFreshStart = true;
    floorHoldFrames = 0;
}

void HumanoidDetector::ForgetRoomAfterCameraMove() {
    ++cameraMovedCount;
    ignoreMotionFrames = 45;
    backgroundDepth.clear();
    walls.clear();
    wallTrials.clear();
    framesSinceWallUpdate = wallUpdateIntervalFrames;
    framesSinceStart = 0;
}

std::vector<HumanoidDetector::DebugEvent> HumanoidDetector::TakeDebugEvents() {
    std::vector<DebugEvent> events;
    events.swap(debugEvents);
    return events;
}

const std::vector<HumanoidDetector::Point3>& HumanoidDetector::GetPointCloud() const {
    return lastPointCloud;
}

const std::vector<HumanoidDetector::TrackedPerson>& HumanoidDetector::GetTrackedPeople() const {
    return publishedPeople;
}

const std::vector<HumanoidDetector::Candidate>& HumanoidDetector::GetSearchers() const {
    return publicCandidates;
}

const std::vector<HumanoidDetector::RejectedBlob>& HumanoidDetector::GetRejectedBlobs() const {
    return rejectedBlobs;
}

std::shared_ptr<const HumanoidDetector::BodySegmentation> HumanoidDetector::GetBodySegmentation() const {
    return latestSegmentation;
}
