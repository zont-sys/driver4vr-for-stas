"""Small dependency-free V4L2 capture for Linux Kinect streams.

The kernel Kinect driver exposes one stream at a time. In its normal module
mode `/dev/video2` is color/IR; with `gspca_kinect depth_mode=1` it exposes the
depth stream. The class below only handles transport and Y10B unpacking. Body
joint estimation is intentionally a separate stage.
"""

from __future__ import annotations

import mmap
import os
import select
import struct
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

try:
    import fcntl
except ImportError:  # V4L2 is Linux-only; keep package importable on Windows.
    fcntl = None  # type: ignore[assignment]


def _ioc(direction: int, number: int, size: int) -> int:
    # Linux asm-generic ioctl encoding: dir(2), size(14), type='V', nr.
    return (direction << 30) | (size << 16) | (ord("V") << 8) | number


_IOW = 1
_IOWR = 3
_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_V4L2_MEMORY_MMAP = 1
_V4L2_PIX_FMT_Y10BPACK = b"Y10B"
_V4L2_PIX_FMT_UYVY = b"UYVY"
_V4L2_FMT_SIZE = 208
_V4L2_REQBUFS_SIZE = 20
_V4L2_BUFFER_SIZE = 88
_VIDIOC_S_FMT = _ioc(_IOWR, 5, _V4L2_FMT_SIZE)
_VIDIOC_REQBUFS = _ioc(_IOWR, 8, _V4L2_REQBUFS_SIZE)
_VIDIOC_QUERYBUF = _ioc(_IOWR, 9, _V4L2_BUFFER_SIZE)
_VIDIOC_QBUF = _ioc(_IOWR, 15, _V4L2_BUFFER_SIZE)
_VIDIOC_DQBUF = _ioc(_IOWR, 17, _V4L2_BUFFER_SIZE)
_VIDIOC_STREAMON = _ioc(_IOW, 18, 4)
_VIDIOC_STREAMOFF = _ioc(_IOW, 19, 4)


@dataclass(frozen=True)
class DepthFrame:
    """Packed 10-bit Kinect depth frame as delivered by V4L2."""

    timestamp: float
    width: int
    height: int
    bytes_per_line: int
    payload: bytes

    @property
    def pixel_count(self) -> int:
        return self.width * self.height

    def pixels(self) -> Iterator[int]:
        packed_row_bytes = (self.width * 10 + 7) // 8
        if self.bytes_per_line < packed_row_bytes:
            raise ValueError("V4L2 bytes_per_line is smaller than packed Y10B row")
        if len(self.payload) < self.bytes_per_line * self.height:
            raise ValueError("V4L2 frame payload is shorter than its padded image layout")
        for row in range(self.height):
            start = row * self.bytes_per_line
            yield from unpack_y10b(self.payload[start : start + packed_row_bytes], self.width)

    def statistics(self) -> dict[str, float | int]:
        minimum = 1023
        maximum = 0
        total = 0
        nonzero = 0
        count = 0
        for value in self.pixels():
            count += 1
            minimum = min(minimum, value)
            maximum = max(maximum, value)
            total += value
            nonzero += value != 0
        return {
            "width": self.width,
            "height": self.height,
            "pixels": count,
            "min": minimum if count else 0,
            "max": maximum if count else 0,
            "mean": total / count if count else 0.0,
            "nonzero": nonzero,
        }


def unpack_y10b(payload: bytes, pixel_count: int) -> Iterator[int]:
    """Decode V4L2 Y10BPACK (four 10-bit pixels in five bytes)."""
    if pixel_count < 0:
        raise ValueError("pixel_count must be non-negative")
    required = ((pixel_count + 3) // 4) * 5
    if len(payload) < required:
        raise ValueError(f"Y10B payload is short: need {required}, got {len(payload)}")
    emitted = 0
    for offset in range(0, required, 5):
        b0, b1, b2, b3, b4 = payload[offset : offset + 5]
        values = (
            b0 | ((b1 & 0x03) << 8),
            (b1 >> 2) | ((b2 & 0x0F) << 6),
            (b2 >> 4) | ((b3 & 0x3F) << 4),
            (b3 >> 6) | (b4 << 2),
        )
        for value in values:
            if emitted == pixel_count:
                return
            yield value
            emitted += 1


class V4L2Capture:
    """MMAP capture for a single raw V4L2 video stream."""

    def __init__(
        self,
        device: str,
        width: int,
        height: int,
        pixel_format: bytes = _V4L2_PIX_FMT_Y10BPACK,
        buffer_count: int = 4,
    ) -> None:
        if fcntl is None or os.name != "posix":
            raise RuntimeError("V4L2 capture is only supported on Linux/POSIX")
        if struct.calcsize("P") != 8:
            raise RuntimeError("V4L2 ioctl layout currently requires 64-bit Linux userspace")
        if buffer_count < 2:
            raise ValueError("at least two V4L2 buffers are required")
        self.device = device
        self.fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        self._maps: list[mmap.mmap] = []
        self._streaming = False
        self.width = width
        self.height = height
        self.bytes_per_line = 0
        self.size_image = 0
        self._requested_width = width
        self._requested_height = height
        self._requested_pixel_format = pixel_format
        self._started = False
        self._closed = False
        self._generation = 0
        self._iterating = False
        self._iterator_lock = threading.Lock()
        try:
            self._set_format(width, height, pixel_format)
            self._allocate_buffers(buffer_count)
        except BaseException:
            self.close()
            raise

    def _set_format(self, width: int, height: int, pixel_format: bytes) -> None:
        if len(pixel_format) != 4:
            raise ValueError("pixel_format must be four bytes")
        fmt = bytearray(_V4L2_FMT_SIZE)
        struct.pack_into("<I", fmt, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
        # struct v4l2_pix_format is the union at offset 8 inside v4l2_format.
        struct.pack_into("<II4s", fmt, 8, width, height, pixel_format)
        struct.pack_into("<I", fmt, 20, 0)  # field: V4L2_FIELD_ANY
        fcntl.ioctl(self.fd, _VIDIOC_S_FMT, fmt, True)
        actual_width, actual_height, actual_format = struct.unpack_from("<II4s", fmt, 8)
        if actual_format != pixel_format:
            raise RuntimeError(
                f"{self.device} selected pixel format {actual_format!r}, expected {pixel_format!r}"
            )
        if (actual_width, actual_height) != (width, height):
            raise RuntimeError(
                f"{self.device} selected {actual_width}x{actual_height}; requested {width}x{height}"
            )
        self.width = actual_width
        self.height = actual_height
        self.bytes_per_line, self.size_image = struct.unpack_from("<II", fmt, 24)
        if self.size_image <= 0:
            raise RuntimeError("V4L2 returned an invalid frame size")

    def _allocate_buffers(self, count: int) -> None:
        request = bytearray(_V4L2_REQBUFS_SIZE)
        struct.pack_into("<IIIII", request, 0, count, _V4L2_BUF_TYPE_VIDEO_CAPTURE, _V4L2_MEMORY_MMAP, 0, 0)
        fcntl.ioctl(self.fd, _VIDIOC_REQBUFS, request, True)
        actual_count = struct.unpack_from("<I", request, 0)[0]
        if actual_count < 2:
            raise RuntimeError("Kinect V4L2 driver returned fewer than two capture buffers")
        for index in range(actual_count):
            query = bytearray(_V4L2_BUFFER_SIZE)
            struct.pack_into("<IIII", query, 0, index, _V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, 0)
            struct.pack_into("<I", query, 60, _V4L2_MEMORY_MMAP)
            fcntl.ioctl(self.fd, _VIDIOC_QUERYBUF, query, True)
            length = struct.unpack_from("<I", query, 72)[0]
            # v4l2_buffer.m.offset is __u32 at the start of the union. The
            # following bytes contain length/reserved fields, so reading a
            # 64-bit value here would produce an invalid mmap offset.
            offset = struct.unpack_from("<I", query, 64)[0]
            self._maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset))

    def _start(self) -> None:
        if self._closed:
            raise RuntimeError("capture is closed")
        if self._started:
            raise RuntimeError("capture stream is already active")
        for index in range(len(self._maps)):
            buffer = bytearray(_V4L2_BUFFER_SIZE)
            struct.pack_into("<IIII", buffer, 0, index, _V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, 0)
            struct.pack_into("<I", buffer, 60, _V4L2_MEMORY_MMAP)
            fcntl.ioctl(self.fd, _VIDIOC_QBUF, buffer, True)
        stream_type = struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE)
        fcntl.ioctl(self.fd, _VIDIOC_STREAMON, stream_type)
        self._streaming = True
        self._started = True
        self._generation += 1

    def frames(self, timeout: float = 2.0) -> Iterator[DepthFrame]:
        with self._iterator_lock:
            if self._iterating:
                raise RuntimeError("V4L2 capture iterator is already active")
            self._iterating = True
        generation = self._generation
        try:
            self._start()
            generation = self._generation
            while True:
                if self._closed or generation != self._generation:
                    return
                ready, _, _ = select.select([self.fd], [], [], timeout)
                if not ready:
                    raise TimeoutError(f"timed out waiting for a frame from {self.device}")
                buffer = bytearray(_V4L2_BUFFER_SIZE)
                struct.pack_into("<I", buffer, 4, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", buffer, 60, _V4L2_MEMORY_MMAP)
                fcntl.ioctl(self.fd, _VIDIOC_DQBUF, buffer, True)
                index = struct.unpack_from("<I", buffer, 0)[0]
                bytes_used = struct.unpack_from("<I", buffer, 8)[0]
                flags = struct.unpack_from("<I", buffer, 12)[0]
                if flags & 0x0040:  # V4L2_BUF_FLAG_ERROR
                    fcntl.ioctl(self.fd, _VIDIOC_QBUF, buffer, True)
                    continue
                if index >= len(self._maps):
                    raise RuntimeError(f"V4L2 returned invalid buffer index {index}")
                if bytes_used > len(self._maps[index]) or bytes_used < self.size_image:
                    fcntl.ioctl(self.fd, _VIDIOC_QBUF, buffer, True)
                    raise RuntimeError(f"invalid V4L2 bytesused={bytes_used}, expected at least {self.size_image}")
                payload = bytes(self._maps[index][:bytes_used])
                # v4l2_buffer.timestamp uses timeval at byte offset 24;
                # V4L2_TIMEVAL_TO_NS / CLOCK_MONOTONIC on modern drivers.
                tv_sec, tv_usec = struct.unpack_from("<qq", buffer, 24)
                timestamp = tv_sec + tv_usec / 1_000_000.0 if tv_sec or tv_usec else time.monotonic()
                try:
                    yield DepthFrame(timestamp, self.width, self.height, self.bytes_per_line, payload)
                finally:
                    if not self._closed and generation == self._generation:
                        fcntl.ioctl(self.fd, _VIDIOC_QBUF, buffer, True)
        finally:
            if not self._closed and generation == self._generation:
                self._stop()
            with self._iterator_lock:
                self._iterating = False

    def _stop(self) -> None:
        if self._streaming:
            try:
                fcntl.ioctl(self.fd, _VIDIOC_STREAMOFF, struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE))
            finally:
                self._streaming = False
                self._started = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._stop()
        for mapped in self._maps:
            mapped.close()
        self._maps.clear()
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "V4L2Capture":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Kinect360DepthSource:
    """Kinect 360 depth source using the Linux gspca V4L2 driver."""

    def __init__(self, device: str = "/dev/video2") -> None:
        self.capture = V4L2Capture(device, width=640, height=488, pixel_format=_V4L2_PIX_FMT_Y10BPACK)

    def frames(self) -> Iterator[DepthFrame]:
        yield from self.capture.frames()

    def close(self) -> None:
        self.capture.close()

    def __enter__(self) -> "Kinect360DepthSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
