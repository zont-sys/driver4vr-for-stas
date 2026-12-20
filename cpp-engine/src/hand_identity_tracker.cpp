#include "driver4vr/hand_identity_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace driver4vr {
namespace {

double distance(Point3f left, Point3f right) noexcept {
    const double dx = static_cast<double>(left.x) - right.x;
    const double dy = static_cast<double>(left.y) - right.y;
    const double dz = static_cast<double>(left.z) - right.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

Point3f add_scaled(Point3f position, Point3f velocity, double seconds) noexcept {
    return {
        static_cast<float>(static_cast<double>(position.x) + velocity.x * seconds),
        static_cast<float>(static_cast<double>(position.y) + velocity.y * seconds),
        static_cast<float>(static_cast<double>(position.z) + velocity.z * seconds)
    };
}

void clamp_velocity(Point3f& velocity, float maximum_speed) noexcept {
    const double speed = distance(velocity, {});
    if (speed > maximum_speed && speed > 0.0) {
        const double factor = static_cast<double>(maximum_speed) / speed;
        velocity.x = static_cast<float>(velocity.x * factor);
        velocity.y = static_cast<float>(velocity.y * factor);
        velocity.z = static_cast<float>(velocity.z * factor);
    }
}

bool finite_point(Point3f value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool valid_config(const HandIdentityConfig& config) noexcept {
    return std::isfinite(config.max_association_distance_m) &&
           config.max_association_distance_m > 0.0F &&
           std::isfinite(config.ambiguity_margin_m) &&
           config.ambiguity_margin_m >= 0.0F &&
           std::isfinite(config.max_association_speed_mps) &&
           config.max_association_speed_mps > 0.0F;
}

} // namespace

HandIdentityTracker::HandIdentityTracker(HandIdentityConfig config)
    : config_(std::move(config)),
      left_filter_(TrackId::LeftHand, config_.temporal),
      right_filter_(TrackId::RightHand, config_.temporal) {
    if (!valid_config(config_)) {
        throw std::invalid_argument("Invalid hand identity association configuration");
    }
}

void HandIdentityTracker::calibrate(
    Point3f anatomical_left_m,
    Point3f anatomical_right_m,
    TimestampNs timestamp_ns,
    float confidence) {
    if (!finite_point(anatomical_left_m) || !finite_point(anatomical_right_m) ||
        !std::isfinite(confidence) ||
        confidence < config_.temporal.min_measurement_confidence || confidence > 1.0F) {
        throw std::invalid_argument("Invalid hand identity calibration measurement");
    }
    if (distance(anatomical_left_m, anatomical_right_m) <
        static_cast<double>(config_.ambiguity_margin_m) * 2.0 + 0.05) {
        throw std::invalid_argument(
            "Hand identity calibration requires two spatially distinct hand positions");
    }

    left_filter_.reset();
    right_filter_.reset();
    memory_ = {};
    anatomical_left_camera_left_ = anatomical_left_m.x < anatomical_right_m.x;
    has_timestamp_ = false;

    (void)left_filter_.update(anatomical_left_m, confidence, timestamp_ns);
    (void)right_filter_.update(anatomical_right_m, confidence, timestamp_ns);

    record_observation(memory_[0], anatomical_left_m, timestamp_ns);
    record_observation(memory_[1], anatomical_right_m, timestamp_ns);
    calibrated_ = true;
    has_timestamp_ = true;
    last_timestamp_ns_ = timestamp_ns;
}

Point3f HandIdentityTracker::predict(
    const TrackMemory& track, TimestampNs timestamp_ns) const {
    if (!track.has_observation || timestamp_ns <= track.last_observed_timestamp_ns) {
        return track.last_observed_position;
    }
    const double elapsed_seconds =
        static_cast<double>(timestamp_ns - track.last_observed_timestamp_ns) / 1'000'000'000.0;
    const double prediction_limit =
        static_cast<double>(config_.temporal.max_prediction_ns) / 1'000'000'000.0;
    return add_scaled(track.last_observed_position, track.velocity_mps,
                      std::min(elapsed_seconds, prediction_limit));
}

bool HandIdentityTracker::active(
    const TrackMemory& track, TimestampNs timestamp_ns) const noexcept {
    return track.has_observation && timestamp_ns >= track.last_observed_timestamp_ns &&
           timestamp_ns - track.last_observed_timestamp_ns <= config_.temporal.max_prediction_ns;
}

void HandIdentityTracker::record_observation(
    TrackMemory& track, Point3f position_m, TimestampNs timestamp_ns) {
    if (track.has_observation && timestamp_ns > track.last_observed_timestamp_ns) {
        const double dt = static_cast<double>(timestamp_ns - track.last_observed_timestamp_ns) /
                          1'000'000'000.0;
        track.velocity_mps = {
            static_cast<float>((position_m.x - track.last_observed_position.x) / dt),
            static_cast<float>((position_m.y - track.last_observed_position.y) / dt),
            static_cast<float>((position_m.z - track.last_observed_position.z) / dt)
        };
        clamp_velocity(track.velocity_mps, config_.max_association_speed_mps);
    } else {
        track.velocity_mps = {};
    }

    track.last_observed_position = position_m;
    track.last_observed_timestamp_ns = timestamp_ns;
    track.has_observation = true;
}

HandTrackingResult HandIdentityTracker::miss_both(
    TimestampNs timestamp_ns, bool ambiguous) {
    HandTrackingResult result;
    result.left_hand = left_filter_.miss(timestamp_ns);
    result.right_hand = right_filter_.miss(timestamp_ns);
    result.identity_ambiguous = ambiguous;
    return result;
}

HandTrackingResult HandIdentityTracker::update(
    const std::vector<AnchorCandidate>& unordered_candidates,
    TimestampNs timestamp_ns) {
    if (has_timestamp_ && timestamp_ns <= last_timestamp_ns_) {
        throw std::invalid_argument("Hand identity timestamps must be strictly increasing");
    }
    if (unordered_candidates.size() > 2) {
        throw std::invalid_argument("Hand identity tracker accepts at most two hand candidates");
    }
    for (const auto& candidate : unordered_candidates) {
        if (!finite_point(candidate.position_m) ||
            !std::isfinite(candidate.confidence) ||
            candidate.confidence <= 0.0F || candidate.confidence > 1.0F) {
            throw std::invalid_argument("Invalid hand candidate supplied to identity tracker");
        }
    }

    has_timestamp_ = true;
    last_timestamp_ns_ = timestamp_ns;

    if (!calibrated_) {
        return miss_both(timestamp_ns, true);
    }
    if (unordered_candidates.empty()) {
        return miss_both(timestamp_ns, false);
    }

    const bool left_active = active(memory_[0], timestamp_ns);
    const bool right_active = active(memory_[1], timestamp_ns);
    const Point3f predicted_left = predict(memory_[0], timestamp_ns);
    const Point3f predicted_right = predict(memory_[1], timestamp_ns);
    const double elapsed_left = memory_[0].has_observation
        ? static_cast<double>(timestamp_ns - memory_[0].last_observed_timestamp_ns) / 1'000'000'000.0
        : 0.0;
    const double elapsed_right = memory_[1].has_observation
        ? static_cast<double>(timestamp_ns - memory_[1].last_observed_timestamp_ns) / 1'000'000'000.0
        : 0.0;
    const double gate_left = config_.max_association_distance_m +
                             config_.max_association_speed_mps * elapsed_left;
    const double gate_right = config_.max_association_distance_m +
                              config_.max_association_speed_mps * elapsed_right;

    std::array<int, 2> assignment{-1, -1}; // candidate index for [left, right]
    bool ambiguous = false;

    if (unordered_candidates.size() == 1) {
        const auto candidate_position = unordered_candidates.front().position_m;
        const double left_distance = left_active
            ? distance(predicted_left, candidate_position)
            : std::numeric_limits<double>::infinity();
        const double right_distance = right_active
            ? distance(predicted_right, candidate_position)
            : std::numeric_limits<double>::infinity();

        if (left_distance <= gate_left && right_distance <= gate_right) {
            if (std::abs(left_distance - right_distance) > config_.ambiguity_margin_m) {
                assignment[left_distance < right_distance ? 0U : 1U] = 0;
            } else {
                ambiguous = true;
            }
        } else if (left_distance <= gate_left) {
            assignment[0] = 0;
        } else if (right_distance <= gate_right) {
            assignment[1] = 0;
        } else {
            ambiguous = true;
        }
    } else if (left_active != right_active) {
        const bool active_is_left = left_active;
        const Point3f active_prediction = active_is_left ? predicted_left : predicted_right;
        const double active_gate = active_is_left ? gate_left : gate_right;
        const double d0 = distance(active_prediction, unordered_candidates[0].position_m);
        const double d1 = distance(active_prediction, unordered_candidates[1].position_m);
        if (d0 <= active_gate && d1 <= active_gate &&
            std::abs(d0 - d1) > config_.ambiguity_margin_m) {
            assignment[active_is_left ? 0U : 1U] = d0 < d1 ? 0 : 1;
            ambiguous = true; // the other candidate has no trustworthy track identity
        } else {
            ambiguous = true;
        }
    } else if (left_active && right_active) {
        const auto candidate0 = unordered_candidates[0].position_m;
        const auto candidate1 = unordered_candidates[1].position_m;

        const double direct_left = left_active ? distance(predicted_left, candidate0)
                                               : std::numeric_limits<double>::infinity();
        const double direct_right = right_active ? distance(predicted_right, candidate1)
                                                 : std::numeric_limits<double>::infinity();
        const double swap_left = left_active ? distance(predicted_left, candidate1)
                                             : std::numeric_limits<double>::infinity();
        const double swap_right = right_active ? distance(predicted_right, candidate0)
                                               : std::numeric_limits<double>::infinity();

        const bool direct_valid = direct_left <= gate_left && direct_right <= gate_right;
        const bool swap_valid = swap_left <= gate_left && swap_right <= gate_right;

        if (direct_valid && swap_valid) {
            const double direct_cost = direct_left + direct_right;
            const double swap_cost = swap_left + swap_right;
            if (std::abs(direct_cost - swap_cost) <= config_.ambiguity_margin_m) {
                ambiguous = true;
            } else if (direct_cost < swap_cost) {
                assignment = {0, 1};
            } else {
                assignment = {1, 0};
            }
        } else if (direct_valid) {
            assignment = {0, 1};
        } else if (swap_valid) {
            assignment = {1, 0};
        } else {
            ambiguous = true;
        }
    } else {
        // Both calibrated tracks have exceeded their prediction horizon.
        // New detections cannot be assigned safely until the user recalibrates.
        ambiguous = true;
    }

    HandTrackingResult result;
    if (assignment[0] >= 0) {
        const auto& candidate = unordered_candidates[static_cast<std::size_t>(assignment[0])];
        result.left_hand = left_filter_.update(
            candidate.position_m, candidate.confidence, timestamp_ns);
        if (result.left_hand.state == TrackingState::Observed) {
            record_observation(memory_[0], candidate.position_m, timestamp_ns);
        } else {
            ambiguous = true;
        }
    } else {
        result.left_hand = left_filter_.miss(timestamp_ns);
    }

    if (assignment[1] >= 0) {
        const auto& candidate = unordered_candidates[static_cast<std::size_t>(assignment[1])];
        result.right_hand = right_filter_.update(
            candidate.position_m, candidate.confidence, timestamp_ns);
        if (result.right_hand.state == TrackingState::Observed) {
            record_observation(memory_[1], candidate.position_m, timestamp_ns);
        } else {
            ambiguous = true;
        }
    } else {
        result.right_hand = right_filter_.miss(timestamp_ns);
    }

    result.identity_ambiguous = ambiguous;
    return result;
}

void HandIdentityTracker::reset() noexcept {
    left_filter_.reset();
    right_filter_.reset();
    memory_ = {};
    calibrated_ = false;
    has_timestamp_ = false;
    last_timestamp_ns_ = 0;
}

} // namespace driver4vr
