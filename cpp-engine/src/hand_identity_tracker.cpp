#include "driver4vr/hand_identity_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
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

    const double no_match = std::numeric_limits<double>::infinity();
    const auto gated_distance = [no_match, timestamp_ns](
        const TemporalPointTracker& filter, bool is_active, Point3f prediction,
        double gate, Point3f candidate) {
        if (!is_active) {
            return no_match;
        }
        const double separation = distance(prediction, candidate);
        return separation <= gate && filter.passes_position_gate(candidate, timestamp_ns)
            ? separation : no_match;
    };
    std::array<std::array<double, 2>, 2> costs{{
        {no_match, no_match}, {no_match, no_match}
    }};
    std::size_t usable_count = 0;
    for (std::size_t i = 0; i < unordered_candidates.size(); ++i) {
        // Observations the temporal filter would reject must not compete for an ID.
        if (unordered_candidates[i].confidence < config_.temporal.min_measurement_confidence) {
            continue;
        }
        ++usable_count;
        const auto candidate = unordered_candidates[i].position_m;
        costs[0][i] = gated_distance(left_filter_, left_active, predicted_left, gate_left, candidate);
        costs[1][i] = gated_distance(right_filter_, right_active, predicted_right, gate_right, candidate);
    }

    if (usable_count == 0) {
        return miss_both(timestamp_ns, false);
    }

    int cluster_hand = -1;
    const double margin = config_.ambiguity_margin_m;
    if (usable_count == 2 && left_active && right_active &&
        distance(predicted_left, predicted_right) > 2.0 * margin &&
        distance(unordered_candidates[0].position_m, unordered_candidates[1].position_m) <= margin) {
        // A tight cluster is a single observation only if both samples
        // independently favor the same one of two separated tracks.
        for (std::size_t hand = 0; hand < costs.size(); ++hand) {
            const Point3f other_prediction = hand == 0 ? predicted_right : predicted_left;
            const auto clearly_wins = [&](std::size_t i) {
                return std::isfinite(costs[hand][i]) &&
                    distance(other_prediction, unordered_candidates[i].position_m) -
                        costs[hand][i] > margin;
            };
            if (clearly_wins(0) && clearly_wins(1)) {
                cluster_hand = static_cast<int>(hand);
                break;
            }
        }
    }

    const double direct_cost = costs[0][0] + costs[1][1];
    const double swap_cost = costs[0][1] + costs[1][0];
    if (cluster_hand >= 0) {
        const auto hand = static_cast<std::size_t>(cluster_hand);
        const auto key = [&](std::size_t i) {
            const auto& candidate = unordered_candidates[i];
            const auto& point = candidate.position_m;
            return std::tuple{costs[hand][i], -candidate.confidence, point.x, point.y, point.z};
        };
        assignment[hand] = key(0) <= key(1) ? 0 : 1;
    } else if (std::isfinite(direct_cost) || std::isfinite(swap_cost)) {
        // Preserve the full-pair rule: don't downgrade a tied pairing to a single match.
        if (std::abs(direct_cost - swap_cost) <= config_.ambiguity_margin_m) {
            ambiguous = true;
        } else {
            assignment = direct_cost < swap_cost ? std::array<int, 2>{0, 1}
                                                 : std::array<int, 2>{1, 0};
        }
    } else {
        // No valid pair. Match at most one observation if it clearly wins against
        // every other plausible hand/candidate match; the other track only predicts.
        double best = no_match;
        double runner_up = no_match;
        std::size_t best_hand = 0;
        int best_candidate = -1;
        for (std::size_t hand = 0; hand < costs.size(); ++hand) {
            for (std::size_t i = 0; i < unordered_candidates.size(); ++i) {
                const double cost = costs[hand][i];
                if (cost < best) {
                    runner_up = best;
                    best = cost;
                    best_hand = hand;
                    best_candidate = static_cast<int>(i);
                } else if (cost < runner_up) {
                    runner_up = cost;
                }
            }
        }
        const bool unique_match = best_candidate >= 0 &&
            runner_up - best > config_.ambiguity_margin_m;
        if (unique_match) {
            assignment[best_hand] = best_candidate;
        }
        ambiguous = !unique_match || usable_count == 2;
    }

    const auto apply_assignment = [&](std::size_t hand, TemporalPointTracker& filter) {
        const int candidate_index = assignment[hand];
        if (candidate_index < 0) {
            return filter.miss(timestamp_ns);
        }

        const auto& candidate = unordered_candidates[static_cast<std::size_t>(candidate_index)];
        const auto tracked = filter.update(candidate.position_m, candidate.confidence, timestamp_ns);
        if (tracked.state == TrackingState::Observed) {
            record_observation(memory_[hand], candidate.position_m, timestamp_ns);
        } else {
            ambiguous = true;
        }
        return tracked;
    };

    HandTrackingResult result;
    result.left_hand = apply_assignment(0, left_filter_);
    result.right_hand = apply_assignment(1, right_filter_);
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
