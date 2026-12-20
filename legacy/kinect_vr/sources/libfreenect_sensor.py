"""Synchronized raw IR + metric-depth input from Kinect v1.

This intentionally never selects VIDEO_RGB or DEPTH_REGISTERED. Both streams
are copied in the libfreenect callbacks, then paired by their unwrapped device
timestamps with a bounded IR age.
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
class KinectSensorFrame:
    timestamp: float
    device_timestamp_ticks: int
    depth_mm: Any
    ir_8bit: Any
    ir_timestamp: float | None


class LibfreenectSensorSource:
    """Capture depth-mm and raw IR concurrently, with no RGB stream."""

    def __init__(
        self,
        device_index: int = 0,
        queue_size: int = 2,
        max_ir_age: float = 0.06,
        resolution: str = "medium",
        capture_ir: bool = True,
    ) -> None:
        if device_index < 0 or queue_size < 1 or max_ir_age < 0:
            raise ValueError("invalid device index, queue size, or IR age")
        if resolution not in {"low", "medium", "high"}:
            raise ValueError("resolution must be low, medium, or high")
        try:
            import freenect
        except ImportError as exc:
            raise RuntimeError("Python libfreenect wrapper is not installed") from exc
        self._freenect = freenect
        self.device_index = device_index
        self.max_ir_age = max_ir_age
        self.resolution = resolution
        self.capture_ir = capture_ir
        self._frames: queue.Queue[KinectSensorFrame] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._ctx: Any = None
        self._dev: Any = None
        self._depth_clock = KinectDeviceClock()
        self._ir_clock = KinectDeviceClock()
        self._latest_ir: Any = None
        self._latest_ir_time: float | None = None
        self._latest_ir_ticks: int | None = None

    def _on_ir(self, _device: object, data: Any, ticks: int) -> None:
        if self._stop.is_set():
            return
        received_at = time.monotonic()
        self._latest_ir = data.copy()
        self._latest_ir_time = self._ir_clock.convert(ticks, received_at=received_at)
        self._latest_ir_ticks = int(ticks)

    def _on_depth(self, _device: object, data: Any, ticks: int) -> None:
        if self._stop.is_set():
            return
        received_at = time.monotonic()
        timestamp = self._depth_clock.convert(ticks, received_at=received_at)
        depth = data.copy()
        ir = self._latest_ir
        ir_time = self._latest_ir_time
        # Ignore stale IR rather than pairing unrelated frames after a stream
        # stall. Depth remains usable without IR.
        if ir_time is not None and abs(timestamp - ir_time) > self.max_ir_age:
            ir, ir_time = None, None
        frame = KinectSensorFrame(timestamp, int(ticks), depth, ir, ir_time)
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frames.put_nowait(frame)
            except queue.Full:
                pass

    def _run(self) -> None:
        f = self._freenect
        try:
            self._ctx = f.init()
            if f.num_devices(self._ctx) <= self.device_index:
                raise RuntimeError(f"Kinect device index {self.device_index} not found")
            self._dev = f.open_device(self._ctx, self.device_index)
            resolution = {
                "low": f.RESOLUTION_LOW,
                "medium": f.RESOLUTION_MEDIUM,
                "high": f.RESOLUTION_HIGH,
            }[self.resolution]
            f.set_depth_mode(self._dev, resolution, f.DEPTH_MM)
            f.set_depth_callback(self._dev, self._on_depth)
            f.start_depth(self._dev)
            if self.capture_ir:
                f.set_video_mode(self._dev, resolution, f.VIDEO_IR_8BIT)
                f.set_video_callback(self._dev, self._on_ir)
                f.start_video(self._dev)
            while not self._stop.is_set():
                f.process_events(self._ctx)
                # The Cython wrapper's poll loop can hold the GIL while it
                # returns from process_events. Yield briefly so the processing
                # thread is not starved (detector latency otherwise jumps from
                # milliseconds to hundreds of milliseconds).
                time.sleep(0.001)
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if self._dev is not None:
                    stops = (f.stop_depth, f.stop_video) if self.capture_ir else (f.stop_depth,)
                    for stop in stops:
                        try:
                            stop(self._dev)
                        except Exception:
                            pass
                    try:
                        f.close_device(self._dev)
                    except Exception:
                        pass
                if self._ctx is not None:
                    f.shutdown(self._ctx)
            finally:
                self._dev = self._ctx = None

    def frames(self, timeout: float = 2.0) -> Iterator[KinectSensorFrame]:
        if self._thread is not None:
            raise RuntimeError("this Kinect source can only be iterated once")
        self._thread = threading.Thread(target=self._run, name="libfreenect-ir-depth", daemon=True)
        self._thread.start()
        try:
            while not self._stop.is_set():
                try:
                    yield self._frames.get(timeout=timeout)
                except queue.Empty:
                    if self._error is not None:
                        raise RuntimeError("libfreenect IR/depth loop failed") from self._error
                    if not self._thread.is_alive():
                        raise RuntimeError("libfreenect IR/depth loop stopped")
                    raise TimeoutError("timed out waiting for a Kinect IR/depth frame")
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=3.0)
        if self._thread and self._thread.is_alive():
            raise RuntimeError("libfreenect IR/depth event loop did not stop")

    def __enter__(self) -> "LibfreenectSensorSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
