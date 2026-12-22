#include "driver4vr/temporal_filter.hpp"

#include <cmath>
#include <stdexcept>

namespace driver4vr {
namespace {

constexpr double pi = 3.14159265358979323846;
constexpr double nanoseconds_per_second = 1'000'000'000.0;

bool finite_point(const Point3f& point) noexcept {
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

Point3f add(Point3f left, Point3f right) noexcept {
    return {left.x + right.x, left.y + right.y, left.z + right.z};
}

Point3f subtract(Point3f left, Point3f right) noexcept {
    return {left.x - right.x, left.y - right.y, left.z - right.z};
}

Point3f scale(Point3f value, double factor) noexcept {
    return {
        static_cast<float>(static_cast<double>(value.x) * factor),
        static_cast<float>(static_cast<double>(value.y) * factor),
        static_cast<float>(static_cast<double>(value.z) * factor)
    };
}

double magnitude(Point3f value) noexcept {
    return std::sqrt(static_cast<double>(value.x) * value.x +
                     static_cast<double>(value.y) * value.y +
                     static_cast<double>(value.z) * value.z);
}

double alpha(double cutoff_hz, double dt_seconds) noexcept {
    const double tau = 1.0 / (2.0 * pi * cutoff_hz);
    return 1.0 / (1.0 + tau / dt_seconds);
}

void clamp_magnitude(Point3f& value, double maximum) noexcept {
    const double length = magnitude(value);
    if (length > maximum && length > 0.0) {
        value = scale(value, maximum / length);
    }
}

bool valid_config(const TemporalFilterConfig& config) noexcept {
    return std::isfinite(config.min_cutoff_hz) && config.min_cutoff_hz > 0.0 &&
           std::isfinite(config.beta) && config.beta >= 0.0 &&
           std::isfinite(config.derivative_cutoff_hz) && config.derivative_cutoff_hz > 0.0 &&
           std::isfinite(config.max_speed_mps) && config.max_speed_mps > 0.0 &&
           std::isfinite(config.outlier_gate_m) && config.outlier_gate_m > 0.0 &&
           std::isfinite(config.confidence_decay_tau_s) && config.confidence_decay_tau_s > 0.0 &&
           std::isfinite(config.min_measurement_confidence) &&
           config.min_measurement_confidence > 0.0F &&
           config.min_measurement_confidence <= 1.0F &&
           config.max_prediction_ns > 0 &&
           config.max_reacquisition_gap_ns >= config.max_prediction_ns &&
           std::isfinite(config.reacquisition_max_step_m) &&
           config.reacquisition_max_step_m > 0.0F;
}

} // namespace

TemporalPointTracker::TemporalPointTracker(TrackId id, TemporalFilterConfig config)
    : id_(id), config_(config) {
    if (id_ != TrackId::Head && id_ != TrackId::LeftHand &&
        id_ != TrackId::RightHand && id_ != TrackId::Neck &&
        id_ != TrackId::LeftShoulder && id_ != TrackId::RightShoulder &&
        id_ != TrackId::LeftElbow && id_ != TrackId::RightElbow) {
        throw std::invalid_argument("Invalid semantic track ID");
    }
    if (!valid_config(config_)) {
        throw std::invalid_argument("Invalid temporal filter configuration");
    }
}

Point3f TemporalPointTracker::prediction_at_horizon() const noexcept {
    const double prediction_seconds =
        static_cast<double>(config_.max_prediction_ns) / nanoseconds_per_second;
    Point3f bounded_position = add(
        last_observed_position_, scale(velocity_mps_, prediction_seconds));
    const double max_displacement = config_.max_speed_mps * prediction_seconds;
    Point3f displacement = subtract(bounded_position, last_observed_position_);
    clamp_magnitude(displacement, max_displacement);
    return add(last_observed_position_, displacement);
}

void TemporalPointTracker::validate_timestamp(TimestampNs timestamp_ns) const {
    if (has_timestamp_ && timestamp_ns <= last_update_ns_) {
        throw std::invalid_argument("Tracking timestamps must be strictly increasing");
    }
}

TrackedPoint TemporalPointTracker::make_output(
    Point3f position, float confidence, TimestampNs timestamp, TrackingState state) const {
    return TrackedPoint{id_, position, confidence, timestamp, state};
}

bool TemporalPointTracker::passes_position_gate(
    Point3f measurement_m, TimestampNs timestamp_ns) const noexcept {
    if (has_timestamp_ && timestamp_ns <= last_update_ns_) {
        return false;
    }
    if (!initialized_ || last_state_ == TrackingState::Lost ||
        timestamp_ns - last_observed_ns_ > config_.max_prediction_ns) {
        return true;
    }

    const double dt_update = static_cast<double>(timestamp_ns - last_update_ns_) /
                             nanoseconds_per_second;
    const double dt_observed = static_cast<double>(timestamp_ns - last_observed_ns_) /
                               nanoseconds_per_second;
    const Point3f gate_prior = reacquiring_ ? reacquisition_target_ :
        add(last_output_position_, scale(velocity_mps_, dt_update));
    const double gate_distance = config_.outlier_gate_m +
                                 config_.max_speed_mps * dt_observed;
    return !(magnitude(subtract(measurement_m, gate_prior)) > gate_distance);
}

TrackedPoint TemporalPointTracker::update(
    Point3f measurement_m, float confidence, TimestampNs timestamp_ns) {
    validate_timestamp(timestamp_ns);
    if (!finite_point(measurement_m) || !std::isfinite(confidence) ||
        confidence < 0.0F || confidence > 1.0F) {
        throw std::invalid_argument("Invalid tracking measurement or confidence");
    }

    if (confidence < config_.min_measurement_confidence) {
        return miss_after_timestamp_validation(timestamp_ns);
    }

    const bool prediction_expired = initialized_ &&
        (timestamp_ns - last_observed_ns_ > config_.max_prediction_ns);
    if (!initialized_) {
        initialized_ = true;
        previous_raw_ = measurement_m;
        derivative_filtered_ = {};
        filtered_position_ = measurement_m;
        last_output_position_ = measurement_m;
        last_observed_position_ = measurement_m;
        velocity_mps_ = {};
        last_observed_confidence_ = confidence;
        last_observed_ns_ = timestamp_ns;
        last_update_ns_ = timestamp_ns;
        reacquisition_target_ = measurement_m;
        reacquiring_ = false;
        has_timestamp_ = true;
        last_state_ = TrackingState::Observed;
        return make_output(measurement_m, confidence, timestamp_ns, TrackingState::Observed);
    }

    if (last_state_ == TrackingState::Lost || prediction_expired) {
        const TimestampNs gap_ns = timestamp_ns - last_observed_ns_;
        const Point3f previous_output = last_state_ == TrackingState::Lost
            ? last_output_position_ : prediction_at_horizon();
        if (gap_ns <= config_.max_reacquisition_gap_ns) {
            Point3f reacquisition_step = subtract(measurement_m, previous_output);
            clamp_magnitude(reacquisition_step, config_.reacquisition_max_step_m);
            last_output_position_ = add(previous_output, reacquisition_step);
            filtered_position_ = measurement_m;
            previous_raw_ = measurement_m;
            derivative_filtered_ = {};
            velocity_mps_ = {};
            // Keep the bounded output as the prediction anchor. The measurement
            // is the new association target while the filtered output catches up.
            last_observed_position_ = last_output_position_;
            reacquisition_target_ = measurement_m;
            reacquiring_ = true;
            last_observed_confidence_ = confidence * 0.75F;
            last_observed_ns_ = timestamp_ns;
            last_update_ns_ = timestamp_ns;
            has_timestamp_ = true;
            last_state_ = TrackingState::Observed;
            return make_output(last_output_position_, last_observed_confidence_,
                               timestamp_ns, TrackingState::Observed);
        }

        // A very long disappearance is a new track, not a short reacquisition.
        previous_raw_ = measurement_m;
        derivative_filtered_ = {};
        filtered_position_ = measurement_m;
        last_output_position_ = measurement_m;
        last_observed_position_ = measurement_m;
        velocity_mps_ = {};
        reacquisition_target_ = measurement_m;
        reacquiring_ = false;
        last_observed_confidence_ = confidence;
        last_observed_ns_ = timestamp_ns;
        last_update_ns_ = timestamp_ns;
        has_timestamp_ = true;
        last_state_ = TrackingState::Observed;
        return make_output(measurement_m, confidence, timestamp_ns, TrackingState::Observed);
    }

    const double dt_update = static_cast<double>(timestamp_ns - last_update_ns_) /
                             nanoseconds_per_second;
    const double dt_observed = static_cast<double>(timestamp_ns - last_observed_ns_) /
                               nanoseconds_per_second;
    if (!(dt_update > 0.0) || !(dt_observed > 0.0)) {
        throw std::invalid_argument("Tracking measurement interval must be positive");
    }

    const Point3f predicted_prior = add(
        last_output_position_, scale(velocity_mps_, dt_update));
    if (!passes_position_gate(measurement_m, timestamp_ns)) {
        return miss_after_timestamp_validation(timestamp_ns);
    }

    const Point3f raw_derivative = scale(
        subtract(measurement_m, previous_raw_), 1.0 / dt_observed);
    const double derivative_alpha = alpha(config_.derivative_cutoff_hz, dt_observed);
    derivative_filtered_ = add(
        derivative_filtered_,
        scale(subtract(raw_derivative, derivative_filtered_), derivative_alpha));

    const double cutoff = config_.min_cutoff_hz +
                          config_.beta * magnitude(derivative_filtered_);
    const double position_alpha = alpha(cutoff, dt_update);
    filtered_position_ = add(
        predicted_prior,
        scale(subtract(measurement_m, predicted_prior), position_alpha));

    if (reacquiring_) {
        Point3f step = subtract(filtered_position_, last_output_position_);
        clamp_magnitude(step, config_.reacquisition_max_step_m);
        filtered_position_ = add(last_output_position_, step);
    }

    velocity_mps_ = scale(
        subtract(filtered_position_, last_output_position_), 1.0 / dt_update);
    clamp_magnitude(velocity_mps_, config_.max_speed_mps);

    previous_raw_ = measurement_m;
    last_output_position_ = filtered_position_;
    last_observed_position_ = filtered_position_;
    last_observed_confidence_ = confidence;
    last_observed_ns_ = timestamp_ns;
    last_update_ns_ = timestamp_ns;
    if (reacquiring_) {
        reacquisition_target_ = measurement_m;
        if (magnitude(subtract(last_output_position_, reacquisition_target_)) <=
            config_.outlier_gate_m) {
            reacquiring_ = false;
        }
    }
    has_timestamp_ = true;
    last_state_ = TrackingState::Observed;
    return make_output(filtered_position_, confidence, timestamp_ns, TrackingState::Observed);
}

TrackedPoint TemporalPointTracker::miss(TimestampNs timestamp_ns) {
    validate_timestamp(timestamp_ns);
    return miss_after_timestamp_validation(timestamp_ns);
}

TrackedPoint TemporalPointTracker::miss_after_timestamp_validation(TimestampNs timestamp_ns) {
    if (!initialized_) {
        last_update_ns_ = timestamp_ns;
        has_timestamp_ = true;
        last_state_ = TrackingState::Lost;
        return make_output({}, 0.0F, timestamp_ns, TrackingState::Lost);
    }

    if (last_state_ == TrackingState::Lost) {
        last_update_ns_ = timestamp_ns;
        has_timestamp_ = true;
        return make_output(last_output_position_, 0.0F, timestamp_ns, TrackingState::Lost);
    }

    const TimestampNs elapsed_ns = timestamp_ns - last_observed_ns_;
    if (elapsed_ns > config_.max_prediction_ns) {
        last_output_position_ = prediction_at_horizon();
        filtered_position_ = last_output_position_;
        velocity_mps_ = {};
        last_update_ns_ = timestamp_ns;
        has_timestamp_ = true;
        last_state_ = TrackingState::Lost;
        return make_output(last_output_position_, 0.0F, timestamp_ns, TrackingState::Lost);
    }

    const double dt_update = static_cast<double>(timestamp_ns - last_update_ns_) /
                             nanoseconds_per_second;
    const double elapsed_seconds = static_cast<double>(elapsed_ns) / nanoseconds_per_second;
    last_output_position_ = add(last_output_position_, scale(velocity_mps_, dt_update));
    const double confidence = static_cast<double>(last_observed_confidence_) *
        std::exp(-elapsed_seconds / config_.confidence_decay_tau_s);
    last_update_ns_ = timestamp_ns;
    has_timestamp_ = true;
    last_state_ = TrackingState::Predicted;
    return make_output(last_output_position_, static_cast<float>(confidence),
                       timestamp_ns, TrackingState::Predicted);
}

void TemporalPointTracker::reset() noexcept {
    initialized_ = false;
    has_timestamp_ = false;
    last_update_ns_ = 0;
    last_observed_ns_ = 0;
    previous_raw_ = {};
    derivative_filtered_ = {};
    filtered_position_ = {};
    last_output_position_ = {};
    last_observed_position_ = {};
    velocity_mps_ = {};
    reacquisition_target_ = {};
    reacquiring_ = false;
    last_observed_confidence_ = 0.0F;
    last_state_ = TrackingState::Lost;
}

} // namespace driver4vr
