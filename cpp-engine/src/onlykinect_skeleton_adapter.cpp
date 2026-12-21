#include "driver4vr/onlykinect_skeleton_adapter.hpp"

#include "HumanoidDetector.h"
#include "KinectFrames.h"
#include "SkeletonEstimator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace driver4vr {
namespace {

using UpstreamJoint = Humanoid::JointType;

class ScopedMilliseconds {
public:
    explicit ScopedMilliseconds(float& destination) noexcept
        : destination_(destination), start_(std::chrono::steady_clock::now()) {
        destination_ = 0.0F;
    }

    ~ScopedMilliseconds() {
        destination_ = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - start_).count();
    }

    ScopedMilliseconds(const ScopedMilliseconds&) = delete;
    ScopedMilliseconds& operator=(const ScopedMilliseconds&) = delete;

private:
    float& destination_;
    std::chrono::steady_clock::time_point start_;
};

TrackedJoint convert_joint(
    const SkeletonEstimator::JointData& input,
    TrackId id,
    TimestampNs timestamp_ns) noexcept {
    TrackingState state = TrackingState::Lost;
    if (input.state == Humanoid::TrackingState::Tracked) {
        state = TrackingState::Observed;
    } else if (input.state == Humanoid::TrackingState::Inferred) {
        state = TrackingState::Predicted;
    }

    const float confidence = state == TrackingState::Lost
        ? 0.0F
        : std::clamp(input.confidence, 0.0F, 1.0F);
    const Point3f position{
        input.position.x / 1000.0F,
        input.position.y / 1000.0F,
        input.position.z / 1000.0F
    };

    // OnlyKinect already applies a per-joint temporal estimator and bone
    // projection. Its tracked joints are depth-supported; inferred joints are
    // deliberately exposed as estimates instead of being called measurements.
    const JointSource source = state == TrackingState::Observed
        ? JointSource::DepthGeometry
        : JointSource::KinematicEstimate;

    return TrackedJoint{
        TrackedPoint{id, position, confidence, timestamp_ns, state},
        source
    };
}

float intersection_over_union(
    std::size_t a_min_x,
    std::size_t a_min_y,
    std::size_t a_max_x,
    std::size_t a_max_y,
    int b_min_x,
    int b_min_y,
    int b_max_x,
    int b_max_y) noexcept {
    const auto bx0 = static_cast<std::size_t>(std::max(0, b_min_x));
    const auto by0 = static_cast<std::size_t>(std::max(0, b_min_y));
    const auto bx1 = static_cast<std::size_t>(std::max(0, b_max_x));
    const auto by1 = static_cast<std::size_t>(std::max(0, b_max_y));

    const auto x0 = std::max(a_min_x, bx0);
    const auto y0 = std::max(a_min_y, by0);
    const auto x1 = std::min(a_max_x, bx1);
    const auto y1 = std::min(a_max_y, by1);
    if (x1 < x0 || y1 < y0) {
        return 0.0F;
    }

    const double intersection =
        static_cast<double>(x1 - x0 + 1U) *
        static_cast<double>(y1 - y0 + 1U);
    const double area_a =
        static_cast<double>(a_max_x - a_min_x + 1U) *
        static_cast<double>(a_max_y - a_min_y + 1U);
    const double area_b =
        static_cast<double>(bx1 - bx0 + 1U) *
        static_cast<double>(by1 - by0 + 1U);
    const double union_area = area_a + area_b - intersection;
    if (!(union_area > 0.0)) {
        return 0.0F;
    }
    return static_cast<float>(intersection / union_area);
}

} // namespace

struct OnlyKinectSkeletonAdapter::Impl {
    HumanoidDetector detector;
    SkeletonEstimator estimator;
    ::DepthFrame upstream_frame;
    float average_ms{};
    int quality{};
    OnlyKinectTimingBreakdown timing{};

    Impl() {
        // Driver4VR currently targets Kinect v1 depth-only capture. Keep this
        // path deterministic and CPU-only, independent of optional CUDA,
        // colour cameras, native USB backends or upstream GUI code.
        detector.useCuda = false;
        detector.useColorEvidence = false;
        detector.segmentBodies = true;
        detector.maxSegmentedBodies = 2;
        detector.minDistanceMm = 350.0F;
        detector.maxDistanceMm = 4500.0F;
        detector.framesToConfirmPerson = 3;
        detector.framesWithHeadToConfirm = 2;
        // The input is depth-only and Driver4VR's geometry detector already
        // selects the intended person. Do not discard a stationary user merely
        // because OnlyKinect cannot collect RGB face/movement proof while the
        // room background is being learned.
        detector.dropFurnitureLikePeople = false;
        detector.framesToProveProvisional = 1'000'000;
        detector.allowNewPersonAtImageEdge = true;
        detector.framesStillWithoutHeadToDrop = 1'000'000;

        estimator.settings.maximumSkeletons = 2;
        estimator.settings.handStates = false;
        estimator.settings.faceCue = false;
        estimator.settings.adaptiveQuality = true;
        estimator.settings.timeBudgetMs = 20.0F;
    }

    void prepare_frame(
        const DepthFrame& frame,
        const CameraIntrinsics& intrinsics) {
        if (!frame.valid()) {
            throw std::invalid_argument("OnlyKinect adapter received an invalid depth frame");
        }
        if (frame.width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            frame.height > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("Depth frame dimensions exceed OnlyKinect limits");
        }
        if (!(std::isfinite(intrinsics.fx) && std::isfinite(intrinsics.fy) &&
              std::isfinite(intrinsics.cx) && std::isfinite(intrinsics.cy) &&
              intrinsics.fx > 0.0F && intrinsics.fy > 0.0F)) {
            throw std::invalid_argument("OnlyKinect adapter received invalid camera intrinsics");
        }

        upstream_frame.width = static_cast<int>(frame.width);
        upstream_frame.height = static_cast<int>(frame.height);
        upstream_frame.isKinectV2 = false;
        upstream_frame.fx = intrinsics.fx;
        upstream_frame.fy = intrinsics.fy;
        upstream_frame.cx = intrinsics.cx;
        upstream_frame.cy = intrinsics.cy;
        upstream_frame.color.reset();
        upstream_frame.data.resize(frame.depth_mm.size());

        // Reuse the same float buffer each frame. OnlyKinect expects millimetres
        // as floats; invalid 0-depth samples remain zero.
        std::transform(
            frame.depth_mm.begin(), frame.depth_mm.end(),
            upstream_frame.data.begin(),
            [](std::uint16_t depth) { return static_cast<float>(depth); });
    }

    int select_person_id(
        bool bounds_valid,
        std::size_t min_x,
        std::size_t min_y,
        std::size_t max_x,
        std::size_t max_y,
        float& selected_iou) const noexcept {
        const auto& people = detector.GetTrackedPeople();
        selected_iou = 0.0F;
        if (people.empty()) {
            return -1;
        }
        // Without Depth bounds, a single OnlyKinect person is the only safe
        // fallback. With valid bounds, even a single person must overlap the
        // Depth-selected target; otherwise it may be a different person.
        if (!bounds_valid) {
            if (people.size() == 1U) {
                selected_iou = 1.0F;
                return people.front().id;
            }
            return -1;
        }

        if (max_x < min_x || max_y < min_y) {
            return -1;
        }

        int best_id = -1;
        float best_overlap = 0.0F;
        for (const auto& person : people) {
            const float overlap = intersection_over_union(
                min_x, min_y, max_x, max_y,
                person.minX, person.minY, person.maxX, person.maxY);
            if (overlap > best_overlap) {
                best_overlap = overlap;
                best_id = person.id;
            }
        }
        selected_iou = best_overlap;
        if (best_id >= 0 && best_overlap >= 0.02F) {
            return best_id;
        }

        return -1;
    }

    UpperBodySkeleton convert(
        const SkeletonEstimator::Skeleton& skeleton,
        TimestampNs timestamp_ns) const noexcept {
        UpperBodySkeleton output;
        output.valid = skeleton.valid;
        output.upstream_person_id = skeleton.id;
        output.tracked_joints = skeleton.trackedJoints;
        output.inferred_joints = skeleton.inferredJoints;
        output.mean_confidence = skeleton.meanConfidence;
        output.yaw_degrees = skeleton.motion.yawDegrees;

        const auto& joints = skeleton.joints;
        const auto get = [&joints](UpstreamJoint joint) -> const SkeletonEstimator::JointData& {
            return joints[static_cast<std::size_t>(joint)];
        };

        output.head = convert_joint(get(UpstreamJoint::Head), TrackId::Head, timestamp_ns);
        output.spine_base = convert_joint(get(UpstreamJoint::SpineBase), TrackId::SpineBase, timestamp_ns);
        output.spine_mid = convert_joint(get(UpstreamJoint::SpineMid), TrackId::SpineMid, timestamp_ns);
        output.spine_shoulder = convert_joint(get(UpstreamJoint::SpineShoulder), TrackId::SpineShoulder, timestamp_ns);
        output.neck = convert_joint(get(UpstreamJoint::Neck), TrackId::Neck, timestamp_ns);

        output.left_shoulder = convert_joint(get(UpstreamJoint::ShoulderLeft), TrackId::LeftShoulder, timestamp_ns);
        output.left_elbow = convert_joint(get(UpstreamJoint::ElbowLeft), TrackId::LeftElbow, timestamp_ns);
        output.left_wrist = convert_joint(get(UpstreamJoint::WristLeft), TrackId::LeftWrist, timestamp_ns);
        output.left_hand = convert_joint(get(UpstreamJoint::HandLeft), TrackId::LeftHand, timestamp_ns);
        output.left_hand_tip = convert_joint(get(UpstreamJoint::HandTipLeft), TrackId::LeftHandTip, timestamp_ns);
        output.left_thumb = convert_joint(get(UpstreamJoint::ThumbLeft), TrackId::LeftThumb, timestamp_ns);

        output.right_shoulder = convert_joint(get(UpstreamJoint::ShoulderRight), TrackId::RightShoulder, timestamp_ns);
        output.right_elbow = convert_joint(get(UpstreamJoint::ElbowRight), TrackId::RightElbow, timestamp_ns);
        output.right_wrist = convert_joint(get(UpstreamJoint::WristRight), TrackId::RightWrist, timestamp_ns);
        output.right_hand = convert_joint(get(UpstreamJoint::HandRight), TrackId::RightHand, timestamp_ns);
        output.right_hand_tip = convert_joint(get(UpstreamJoint::HandTipRight), TrackId::RightHandTip, timestamp_ns);
        output.right_thumb = convert_joint(get(UpstreamJoint::ThumbRight), TrackId::RightThumb, timestamp_ns);

        const bool shoulders_available =
            valid_tracked_point(output.left_shoulder.point) &&
            valid_tracked_point(output.right_shoulder.point) &&
            output.left_shoulder.point.state != TrackingState::Lost &&
            output.right_shoulder.point.state != TrackingState::Lost;
        const bool both_arm_chains_available =
            valid_tracked_point(output.left_elbow.point) &&
            valid_tracked_point(output.right_elbow.point) &&
            output.left_elbow.point.state != TrackingState::Lost &&
            output.right_elbow.point.state != TrackingState::Lost;
        output.anatomical_sides_valid =
            output.valid && shoulders_available && both_arm_chains_available;
        return output;
    }

    UpperBodySkeleton update(
        const DepthFrame& frame,
        const CameraIntrinsics& intrinsics,
        TimestampNs timestamp_ns,
        bool selected_bounds_valid,
        std::size_t selected_min_x,
        std::size_t selected_min_y,
        std::size_t selected_max_x,
        std::size_t selected_max_y) {
        timing = {};
        ScopedMilliseconds total_timer(timing.total_ms);
        {
            ScopedMilliseconds conversion_timer(timing.input_conversion_ms);
            prepare_frame(frame, intrinsics);
        }
        {
            ScopedMilliseconds detector_timer(timing.detector_ms);
            (void)detector.Update(upstream_frame);
        }
        const auto segmentation = detector.GetBodySegmentation();
        const auto& detected_people = detector.GetTrackedPeople();
        const std::size_t segmented_people = segmentation ? segmentation->people.size() : 0U;
        const double seconds = static_cast<double>(timestamp_ns) / 1'000'000'000.0;
        {
            ScopedMilliseconds estimator_timer(timing.estimator_ms);
            estimator.Update(segmentation, upstream_frame, seconds);
        }

        average_ms = estimator.GetAverageFrameMs();
        quality = estimator.GetQualityLevel();

        const auto& skeletons = estimator.GetSkeletons();
        float selected_iou = 0.0F;
        const int selected_id = select_person_id(
            selected_bounds_valid, selected_min_x, selected_min_y,
            selected_max_x, selected_max_y, selected_iou);
        if (skeletons.empty()) {
            UpperBodySkeleton empty;
            empty.upstream_detected_people = static_cast<int>(detected_people.size());
            empty.upstream_segmented_people = static_cast<int>(segmented_people);
            empty.upstream_skeleton_count = 0;
            empty.selected_person_iou = selected_iou;
            return empty;
        }

        const SkeletonEstimator::Skeleton* selected = nullptr;
        for (const auto& skeleton : skeletons) {
            if (selected_id >= 0 && skeleton.id == selected_id) {
                selected = &skeleton;
                break;
            }
        }
        // Never substitute an unrelated sole skeleton when the selected
        // person ID did not match. A missing match is safer than an identity swap.
        if (selected == nullptr) {
            UpperBodySkeleton empty;
            empty.upstream_detected_people = static_cast<int>(detected_people.size());
            empty.upstream_segmented_people = static_cast<int>(segmented_people);
            empty.upstream_skeleton_count = static_cast<int>(skeletons.size());
            empty.selected_person_iou = selected_iou;
            return empty;
        }
        UpperBodySkeleton output = convert(*selected, timestamp_ns);
        output.upstream_detected_people = static_cast<int>(detected_people.size());
        output.upstream_segmented_people = static_cast<int>(segmented_people);
        output.upstream_skeleton_count = static_cast<int>(skeletons.size());
        output.selected_person_iou = selected_iou;
        return output;
    }

    bool set_trace_enabled(bool enabled) noexcept {
#ifdef DRIVER4VR_ENABLE_ONLYKINECT_TRACE
        estimator.SetTrace(enabled);
        return true;
#else
        (void)enabled;
        return false;
#endif
    }

    std::string take_trace() {
        return estimator.TakeTrace();
    }

    void reset() noexcept {
        detector.ResetTracking();
        detector.OnCameraMoved();
        estimator.Reset();
        average_ms = 0.0F;
        quality = 0;
        timing = {};
        upstream_frame = ::DepthFrame{};
    }
};

OnlyKinectSkeletonAdapter::OnlyKinectSkeletonAdapter()
    : impl_(std::make_unique<Impl>()) {}

OnlyKinectSkeletonAdapter::~OnlyKinectSkeletonAdapter() = default;
OnlyKinectSkeletonAdapter::OnlyKinectSkeletonAdapter(OnlyKinectSkeletonAdapter&&) noexcept = default;
OnlyKinectSkeletonAdapter& OnlyKinectSkeletonAdapter::operator=(OnlyKinectSkeletonAdapter&&) noexcept = default;

UpperBodySkeleton OnlyKinectSkeletonAdapter::update(
    const DepthFrame& frame,
    const CameraIntrinsics& intrinsics,
    TimestampNs timestamp_ns,
    bool selected_bounds_valid,
    std::size_t selected_min_x,
    std::size_t selected_min_y,
    std::size_t selected_max_x,
    std::size_t selected_max_y) {
    return impl_->update(
        frame, intrinsics, timestamp_ns, selected_bounds_valid,
        selected_min_x, selected_min_y, selected_max_x, selected_max_y);
}

void OnlyKinectSkeletonAdapter::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

float OnlyKinectSkeletonAdapter::average_frame_ms() const noexcept {
    return impl_ ? impl_->average_ms : 0.0F;
}

int OnlyKinectSkeletonAdapter::quality_level() const noexcept {
    return impl_ ? impl_->quality : 0;
}

OnlyKinectTimingBreakdown OnlyKinectSkeletonAdapter::timings() const noexcept {
    return impl_ ? impl_->timing : OnlyKinectTimingBreakdown{};
}

bool OnlyKinectSkeletonAdapter::set_trace_enabled(bool enabled) noexcept {
    return impl_ && impl_->set_trace_enabled(enabled);
}

std::string OnlyKinectSkeletonAdapter::take_trace() {
    return impl_ ? impl_->take_trace() : std::string{};
}

} // namespace driver4vr
