"""Linux Kinect 360 adapter boundary.

This module intentionally does not pretend that libfreenect supplies a body
skeleton: it supplies RGB/depth frames. A pose backend must be selected and
implemented before this source can emit PoseFrame objects. Keeping the error
explicit is safer than silently producing incorrect VR tracking.
"""

from __future__ import annotations

from collections.abc import Iterator

from ..model import PoseFrame


class Kinect360LinuxSource:
    """Placeholder for the real libfreenect + pose-estimator pipeline."""

    def __init__(self, device_index: int = 0) -> None:
        if device_index < 0:
            raise ValueError("device_index must be non-negative")
        self.device_index = device_index

    def frames(self) -> Iterator[PoseFrame]:
        raise RuntimeError(
            "Kinect 360 Linux backend is not enabled yet: install libfreenect "
            "and choose a skeleton pose backend (libfreenect alone has no joints)."
        )
        yield  # pragma: no cover - keeps this method a generator

    def close(self) -> None:
        pass

    def __enter__(self) -> "Kinect360LinuxSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
