#pragma once

#include "driver4vr/tracking_types.hpp"

#include <cstdint>

namespace driver4vr {

struct TemporalFilterConfig {
    double min_cutoff_hz{1.0};
    double beta{0.025};
    double derivative_cutoff_hz{1.0};
    double max_speed_mps{6.0};
    double outlier_gate_m{0.20};
    double confidence_decay_tau_s{0.12};
    float min_measurement_confidence{0.05F};
    TimestampNs max_prediction_ns{200'000'000ULL};
    TimestampNs max_reacquisition_gap_ns{600'000'000ULL};
    float reacquisition_max_step_m{0.20F};
};

// Timestamp-aware One Euro position filter with bounded constant-velocity
// prediction. It deliberately tracks one semantic ID; it never assigns
// anatomical left/right from image coordinates.
class TemporalPointTracker {
public:
    explicit TemporalPointTracker(TrackId id, TemporalFilterConfig config = {});

    [[nodiscard]] TrackedPoint update(
        Point3f measurement_m, float confidence, TimestampNs timestamp_ns);
    [[nodiscard]] TrackedPoint miss(TimestampNs timestamp_ns);
    void reset() noexcept;

    [[nodiscard]] TrackId id() const noexcept { return id_; }

private:
    friend class HandIdentityTracker;

    [[nodiscard]] bool passes_position_gate(Point3f measurement_m, TimestampNs timestamp_ns) const noexcept;
    [[nodiscard]] Point3f prediction_at_horizon() const noexcept;
    void validate_timestamp(TimestampNs timestamp_ns) const;
    [[nodiscard]] TrackedPoint miss_after_timestamp_validation(TimestampNs timestamp_ns);
    [[nodiscard]] TrackedPoint make_output(
        Point3f position, float confidence, TimestampNs timestamp, TrackingState state) const;

    TrackId id_;
    TemporalFilterConfig config_;
    bool initialized_{false};
    bool has_timestamp_{false};
    TimestampNs last_update_ns_{0};
    TimestampNs last_observed_ns_{0};
    Point3f previous_raw_{};
    Point3f derivative_filtered_{};
    Point3f filtered_position_{};
    Point3f last_output_position_{};
    Point3f last_observed_position_{};
    Point3f velocity_mps_{};
    Point3f reacquisition_target_{};
    bool reacquiring_{false};
    float last_observed_confidence_{0.0F};
    TrackingState last_state_{TrackingState::Lost};
};

} // namespace driver4vr
