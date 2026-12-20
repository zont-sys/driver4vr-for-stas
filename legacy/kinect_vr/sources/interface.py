"""Contracts for device-specific pose sources.

The core consumes PoseFrame objects only. A future libfreenect/OpenNI/NiTE
adapter can implement this protocol without adding native dependencies to the
predictor or to the demo/test path.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from ..model import PoseFrame


class PoseSource(Protocol):
    def frames(self) -> Iterator[PoseFrame]:
        """Yield observations with monotonic timestamps until stopped."""

    def close(self) -> None:
        """Release the camera and native resources."""

    def __enter__(self) -> "PoseSource": ...

    def __exit__(self, *_: object) -> None: ...
