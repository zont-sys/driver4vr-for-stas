"""Convert Kinect v1 libfreenect's 32-bit 60 MHz clock to monotonic seconds."""

from __future__ import annotations

import time


class KinectDeviceClock:
    """Unwrap the Kinect callback timestamp (uint32 ticks at 60 MHz).

    The 32-bit sensor clock wraps about every 71.6 seconds. Convert deltas,
    rather than treating the device counter as milliseconds or wall time, and
    anchor the first sample to Python's monotonic clock.

    Some wrappers/streams (observed with the installed ``freenect.so`` on the
    IR endpoint) report the same device timestamp for every frame even though
    pixel data changes. When the raw counter does not advance, fall back to
    the host monotonic arrival time for that frame and keep the mapping
    continuous in case hardware ticks resume later.
    """

    TICKS_PER_SECOND = 60_000_000
    TICK_MASK = 0xFFFFFFFF

    def __init__(self) -> None:
        self._last_raw: int | None = None
        self._elapsed_ticks = 0
        self._monotonic_origin: float | None = None
        self._shift = 0.0
        self._last_output: float | None = None

    def _tick_time(self) -> float:
        assert self._monotonic_origin is not None
        return (
            self._monotonic_origin
            + self._elapsed_ticks / self.TICKS_PER_SECOND
            + self._shift
        )

    def convert(self, raw_timestamp: int, received_at: float | None = None) -> float:
        raw = int(raw_timestamp) & self.TICK_MASK
        received = time.monotonic() if received_at is None else received_at
        if self._last_raw is None:
            self._last_raw = raw
            self._monotonic_origin = received
            self._last_output = received
            return received

        # Unsigned subtraction accounts for uint32 rollover.
        delta = (raw - self._last_raw) & self.TICK_MASK
        if delta == 0:
            # Non-advancing device counter: use host arrival time, never
            # moving backwards, and shift the tick mapping by the same amount
            # so subsequent real ticks continue smoothly.
            tick_time = self._tick_time()
            previous = tick_time if self._last_output is None else max(tick_time, self._last_output)
            output = max(received, previous)
            self._shift += output - tick_time
            self._last_output = output
            return output

        self._elapsed_ticks += delta
        output = self._tick_time()
        if self._last_output is not None and output < self._last_output:
            output = self._last_output
        self._last_raw = raw
        self._last_output = output
        return output
