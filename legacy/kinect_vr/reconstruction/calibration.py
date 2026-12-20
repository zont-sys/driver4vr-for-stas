"""User body calibration for the mathematical skeleton solver.

The defaults describe a ~1.75 m adult and scale with body height. Every value
is explicit so a user can override proportions that differ from the scaled
defaults instead of forcing everyone into one body model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

# Fraction of body height for each segment, tuned to hit round values at 1.75 m.
_HEIGHT_RATIOS = {
    "shoulder_width_m": 0.229,
    "upper_arm_m": 0.172,
    "forearm_m": 0.149,
    "neck_m": 0.057,
    "torso_m": 0.286,
    "hip_width_m": 0.171,
    "thigh_m": 0.246,
    "shin_m": 0.246,
    "foot_m": 0.091,
}


@dataclass(frozen=True)
class BodyCalibration:
    height_m: float = 1.75
    shoulder_width_m: float = 0.40
    upper_arm_m: float = 0.30
    forearm_m: float = 0.26
    neck_m: float = 0.10
    torso_m: float = 0.50
    hip_width_m: float = 0.30
    thigh_m: float = 0.43
    shin_m: float = 0.43
    foot_m: float = 0.16
    neutral_yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.height_m, self.shoulder_width_m, self.upper_arm_m,
            self.forearm_m, self.neck_m, self.torso_m, self.hip_width_m,
            self.thigh_m, self.shin_m, self.foot_m, self.neutral_yaw_deg,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("calibration values must be finite")
        if not 0.5 <= self.height_m <= 2.5:
            raise ValueError("height_m must be between 0.5 and 2.5 metres")
        for name in (
            "shoulder_width_m", "upper_arm_m", "forearm_m", "neck_m",
            "torso_m", "hip_width_m", "thigh_m", "shin_m", "foot_m",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_height(cls, height_m: float, **overrides: float) -> "BodyCalibration":
        """Scale default proportions to ``height_m`` with optional overrides."""
        if not math.isfinite(height_m) or not 0.5 <= height_m <= 2.5:
            raise ValueError("height_m must be between 0.5 and 2.5 metres")
        known = set(_HEIGHT_RATIOS) | {"neutral_yaw_deg"}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown calibration fields: {sorted(unknown)}")
        values = {name: round(height_m * ratio, 4) for name, ratio in _HEIGHT_RATIOS.items()}
        values.update(overrides)
        return cls(height_m=height_m, **values)

    def with_overrides(self, **overrides: float) -> "BodyCalibration":
        known = set(self.__dataclass_fields__) - {"height_m"}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown calibration fields: {sorted(unknown)}")
        return replace(self, **overrides)
