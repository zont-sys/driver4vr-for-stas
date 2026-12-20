"""Direct Kinect v1 depth source using the system libfreenect Python wrapper.

The wrapper invokes callbacks from its event thread, so callbacks only copy a
frame into a small queue. Pose estimation must happen outside the callback.
The device timestamp is converted to the process monotonic clock and is kept
monotonic for the predictor.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .device_clock import KinectDeviceClock


@dataclass(frozen=True)
class FreenectDepthFrame:
    timestamp: float
    device_timestamp_ticks: int
    data: Any

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    def statistics(self) -> dict[str, float | int]:
        # numpy is supplied by the libfreenect wrapper on supported installs.
        pixels = self.data
        nonzero = pixels[pixels > 0]
        return {
            "width": self.width,
            "height": self.height,
            "min": int(nonzero.min()) if nonzero.size else 0,
            "max": int(nonzero.max()) if nonzero.size else 0,
            "mean": float(nonzero.mean()) if nonzero.size else 0.0,
            "nonzero": int(nonzero.size),
        }


class LibfreenectDepthSource:
    """Yield real Kinect depth frames from libfreenect's callback API."""

    def __init__(self, device_index: int = 0, queue_size: int = 2) -> None:
        if device_index < 0 or queue_size < 1:
            raise ValueError("device_index must be non-negative and queue_size positive")
        try:
            import freenect
        except ImportError as exc:
            raise RuntimeError("Python libfreenect wrapper is not installed") from exc
        self._freenect = freenect
        self.device_index = device_index
        self._frames: queue.Queue[FreenectDepthFrame] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._ctx: Any = None
        self._dev: Any = None
        self._clock = KinectDeviceClock()

    def _on_depth(self, _device: object, data: Any, device_timestamp: int) -> None:
        if self._stop.is_set():
            return
        received_at = time.monotonic()
        # The callback owns/reuses its buffer; copy before returning.
        copied = data.copy()
        timestamp = self._clock.convert(device_timestamp, received_at=received_at)
        frame = FreenectDepthFrame(timestamp, int(device_timestamp), copied)
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            # Keep latency low: discard the oldest frame rather than building
            # a queue of stale tracking data.
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(frame)
            except queue.Full:
                pass

    def _run(self) -> None:
        try:
            f = self._freenect
            self._ctx = f.init()
            if f.num_devices(self._ctx) <= self.device_index:
                raise RuntimeError(f"Kinect device index {self.device_index} not found")
            self._dev = f.open_device(self._ctx, self.device_index)
            # Raw metric depth. DEPTH_REGISTERED is deliberately not used:
            # the IR and depth camera grids must remain independent.
            f.set_depth_mode(self._dev, f.RESOLUTION_MEDIUM, f.DEPTH_MM)
            f.set_depth_callback(self._dev, self._on_depth)
            f.start_depth(self._dev)
            while not self._stop.is_set():
                f.process_events(self._ctx)
                # See LibfreenectSensorSource: yield the GIL between polls.
                time.sleep(0.001)
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if self._dev is not None:
                    try:
                        self._freenect.stop_depth(self._dev)
                    except Exception:
                        pass
                    try:
                        self._freenect.close_device(self._dev)
                    except Exception:
                        pass
                if self._ctx is not None:
                    self._freenect.shutdown(self._ctx)
            finally:
                self._dev = None
                self._ctx = None

    def _body(self, *_: object) -> None:
        if self._stop.is_set():
            raise self._freenect.Kill

    def frames(self, timeout: float = 2.0) -> Iterator[FreenectDepthFrame]:
        if self._thread is not None:
            raise RuntimeError("this Kinect source can only be iterated once")
        self._thread = threading.Thread(target=self._run, name="libfreenect-depth", daemon=True)
        self._thread.start()
        try:
            while not self._stop.is_set():
                try:
                    yield self._frames.get(timeout=timeout)
                except queue.Empty:
                    if self._error is not None:
                        raise RuntimeError("libfreenect depth loop failed") from self._error
                    if self._thread and not self._thread.is_alive():
                        raise RuntimeError("libfreenect depth loop stopped without a frame")
                    raise TimeoutError("timed out waiting for a libfreenect depth frame")
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=3.0)
        if self._thread and self._thread.is_alive():
            raise RuntimeError("libfreenect event loop did not stop")

    def __enter__(self) -> "LibfreenectDepthSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
