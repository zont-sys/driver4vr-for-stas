"""Simple UDP JSON output for debugging and future VR bridges."""

from __future__ import annotations

import json
import math
import socket
import ipaddress

from ..model import PoseEstimate


class UdpJsonOutput:
    def __init__(self, host: str, port: int) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("UDP port must be in 1..65535")
        # Accept hostnames and both IPv4/IPv6 literals; socket resolution picks
        # the matching address family at send time.
        if not host:
            raise ValueError("UDP host must not be empty")
        self.address = (host, port)
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._socket = socket.socket(family, socket.SOCK_DGRAM)
        self._sequence = 0

    def send(self, estimate: PoseEstimate) -> None:
        message = {
            "protocol": "kinect-vr.pose",
            "version": 1,
            "sequence": self._sequence,
            "pose": estimate.to_dict(),
        }
        payload = json.dumps(message, separators=(",", ":"), allow_nan=False).encode("utf-8")
        # Loopback VR bridges accept datagrams up to the UDP limit, but keep a
        # conservative cap well below 64 KiB. A full solved skeleton is ~4 KB.
        if len(payload) > 16384:
            raise ValueError(f"UDP pose message is too large for a safe datagram: {len(payload)} bytes")
        self._socket.sendto(payload, self.address)
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF

    def close(self) -> None:
        self._socket.close()

    def __enter__(self) -> "UdpJsonOutput":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
