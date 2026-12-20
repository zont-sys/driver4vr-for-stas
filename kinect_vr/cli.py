"""Command-line development runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque

from .predictor import PosePredictor
from .sources.demo import demo_frames
from .output.udp import UdpJsonOutput
from .sources.libfreenect import LibfreenectDepthSource
from .sources.libfreenect_ir import LibfreenectIrSource
from .sources.libfreenect_sensor import LibfreenectSensorSource
from .reconstruction.calibration import BodyCalibration
from .tracking.detectors import DETECTOR_CHOICES, create_detector
from .tracking.pipeline import TrackingPipeline
from .gui import KinectGui


def _udp_address(value: str) -> tuple[str, int]:
    if value.startswith("["):
        closing = value.find("]")
        if closing < 0 or value[closing + 1 : closing + 2] != ":":
            raise argparse.ArgumentTypeError("expected HOST:PORT or [IPv6]:PORT")
        host, port_text = value[1:closing], value[closing + 2 :]
    else:
        host, separator, port_text = value.rpartition(":")
        if not separator:
            raise argparse.ArgumentTypeError("expected HOST:PORT or [IPv6]:PORT")
    if not host:
        raise argparse.ArgumentTypeError("expected HOST:PORT, for example 127.0.0.1:9000")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("PORT must be between 1 and 65535")
    return host, port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kinect-to-VR pose prediction prototype")
    parser.add_argument(
        "--source",
        choices=("demo", "kinect-depth", "kinect-libfreenect", "kinect-ir", "kinect-track"),
        default="demo",
        help="pose/depth input source",
    )
    parser.add_argument("--device", default="/dev/video2", help="V4L2 device for kinect-depth")
    parser.add_argument("--frames", type=int, default=30, help="number of frames for kinect-depth")
    parser.add_argument("--duration", type=float, default=5.0, help="demo duration in seconds")
    parser.add_argument("--rate", type=float, default=30.0, help="demo frame rate")
    parser.add_argument("--prediction-ms", type=float, default=35.0, help="prediction lead in milliseconds")
    parser.add_argument("--max-extrapolation-ms", type=float, default=200.0, help="maximum dropout prediction horizon")
    parser.add_argument("--confidence-half-life-ms", type=float, default=120.0, help="confidence half-life during dropout")
    parser.add_argument("--height", type=float, default=1.75, help="user height in metres for body reconstruction")
    parser.add_argument("--shoulder-width", type=float, help="override shoulder width in metres")
    parser.add_argument("--upper-arm", type=float, help="override upper-arm length in metres")
    parser.add_argument("--forearm", type=float, help="override forearm length in metres")
    parser.add_argument(
        "--body-follow",
        type=float,
        default=0.15,
        help="how much the torso follows head yaw (0..1; keep small)",
    )
    parser.add_argument("--udp", type=_udp_address, help="also send JSON datagrams to HOST:PORT")
    parser.add_argument("--gui", action="store_true", help="open the local IR/depth tracking GUI")
    parser.add_argument("--gui-port", type=int, default=8765, help="local GUI HTTP port")
    parser.add_argument("--verbose", action="store_true", help="print the full per-frame JSON tracking estimate")
    parser.add_argument(
        "--compute",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="detector compute backend (auto currently selects CPU for stable frame rate)",
    )
    parser.add_argument(
        "--detector",
        choices=DETECTOR_CHOICES,
        default="auto",
        help="head/hand detector: auto (neural if weights exist, else geometric), neural, or geometric",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="path to neural weights (.npz); defaults to models/neural_depth_pose_v1.npz",
    )
    args = parser.parse_args(argv)
    if (args.duration <= 0 or args.rate <= 0 or args.prediction_ms < 0
            or args.max_extrapolation_ms <= 0 or args.confidence_half_life_ms <= 0):
        parser.error("duration/rate and predictor horizons must be positive; prediction-ms cannot be negative")
    if not 0.5 <= args.height <= 2.5:
        parser.error("height must be between 0.5 and 2.5 metres")
    if not 0.0 <= args.body_follow <= 1.0:
        parser.error("body-follow must be between 0 and 1")
    for flag, value in (
        ("--shoulder-width", args.shoulder_width),
        ("--upper-arm", args.upper_arm),
        ("--forearm", args.forearm),
    ):
        if value is not None and value <= 0:
            parser.error(f"{flag} must be positive")

    if args.gui:
        try:
            KinectGui(
                port=args.gui_port,
                backend=args.compute,
                detector=args.detector,
                model_path=args.model,
            ).run()
        except OSError as exc:
            print(f"Could not start Kinect GUI: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.udp and args.source in ("kinect-depth", "kinect-libfreenect", "kinect-ir"):
        parser.error("--udp requires pose estimates; select --source kinect-track or demo")

    if args.source in ("kinect-depth", "kinect-libfreenect", "kinect-ir", "kinect-track"):
        if args.frames <= 0:
            parser.error("frames must be positive")
        try:
            if args.source == "kinect-depth":
                from .sources.v4l2 import Kinect360DepthSource

                source_type, source_kwargs = Kinect360DepthSource, {"device": args.device}
            elif args.source == "kinect-ir":
                source_type, source_kwargs = LibfreenectIrSource, {}
            elif args.source == "kinect-track":
                # DEPTH_MM is supported by libfreenect in medium mode. The IR
                # projector remains active for depth; skip the extra IR camera
                # video stream to maximize sensor cadence.
                source_type, source_kwargs = LibfreenectSensorSource, {
                    "resolution": "medium",
                    "capture_ir": False,
                }
            else:
                source_type, source_kwargs = LibfreenectDepthSource, {}
            if args.source == "kinect-track":
                overrides = {
                    field: value
                    for field, value in (
                        ("shoulder_width_m", args.shoulder_width),
                        ("upper_arm_m", args.upper_arm),
                        ("forearm_m", args.forearm),
                    )
                    if value is not None
                }
                calibration = BodyCalibration.from_height(args.height, **overrides)
                pipeline = TrackingPipeline(
                    calibration=calibration,
                    max_prediction=args.max_extrapolation_ms / 1000.0,
                    confidence_half_life=args.confidence_half_life_ms / 1000.0,
                    body_follow=args.body_follow,
                )
                detector = create_detector(
                    args.detector, backend=args.compute, model_path=args.model
                )
            with source_type(**source_kwargs) as source:
                previous_frame_timestamp = None
                for index, frame in enumerate(source.frames()):
                    processing_started = time.perf_counter()
                    estimate = None
                    if args.source == "kinect-track":
                        observation = detector.detect(frame.depth_mm, frame.timestamp)
                        if observation is not None:
                            pipeline.push(observation)
                        # The lead compensates capture/display latency; the
                        # tracker itself bounds the total prediction horizon.
                        estimate = pipeline.estimate(
                            frame.timestamp + args.prediction_ms / 1000.0
                        )
                        result = {
                            "frame": index,
                            "timestamp": frame.timestamp,
                            "device_timestamp_ticks": frame.device_timestamp_ticks,
                            "detected": observation is not None,
                            "joints": (
                                {name: joint.to_dict() for name, joint in observation.joints.items()}
                                if observation is not None
                                else {}
                            ),
                            "prediction": estimate.to_dict() if estimate else None,
                            "ir_available": frame.ir_8bit is not None,
                        }
                    else:
                        result = {
                            "frame": index,
                            "timestamp": frame.timestamp,
                            "device_timestamp_ticks": frame.device_timestamp_ticks,
                            **frame.statistics(),
                        }
                    if args.source == "kinect-track" and not args.verbose:
                        prediction = result.get("prediction") or {}
                        estimate_joints = prediction.get("joints", {})
                        hand_status = prediction.get("hand_status", {})
                        head_point = prediction.get("points", {}).get("head", {})
                        head_position = head_point.get("position", {})
                        processing_ms = (time.perf_counter() - processing_started) * 1000.0
                        compact = {
                            "frame": index,
                            "timestamp": frame.timestamp,
                            "detected": result.get("detected", False),
                            "detector": f"{detector.name}/{detector.backend}",
                            "compute_backend": detector.backend,
                            "processing_ms": round(processing_ms, 2),
                            "frame_interval_ms": round((frame.timestamp - previous_frame_timestamp) * 1000.0, 2)
                            if previous_frame_timestamp is not None
                            else None,
                            "head": estimate_joints.get("head", {}).get("position"),
                            "head_state": head_position.get("state"),
                            "head_yaw_deg": head_point.get("yaw_deg"),
                            "head_rotation_confidence": head_point.get("rotation_confidence"),
                            "left": hand_status.get("hand_left"),
                            "right": hand_status.get("hand_right"),
                            "ir_available": frame.ir_8bit is not None,
                        }
                        print(json.dumps(compact, separators=(",", ":")), flush=True)
                    else:
                        print(json.dumps(result), flush=True)
                    if args.udp and args.source == "kinect-track" and estimate is not None:
                        if "udp_output" not in locals():
                            udp_output = UdpJsonOutput(*args.udp)
                        udp_output.send(estimate)
                    if index + 1 >= args.frames:
                        break
                    previous_frame_timestamp = frame.timestamp
        except KeyboardInterrupt:
            print("Kinect capture stopped.", file=sys.stderr)
            return 0
        except (OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
            print(f"Kinect capture failed: {exc}", file=sys.stderr)
            return 2
        finally:
            if "udp_output" in locals():
                udp_output.close()
        return 0

    predictor = PosePredictor(
        prediction_lead=args.prediction_ms / 1000.0,
        max_extrapolation=args.max_extrapolation_ms / 1000.0,
        confidence_half_life=args.confidence_half_life_ms / 1000.0,
    )
    output = UdpJsonOutput(*args.udp) if args.udp else None
    demo_time = 0.0
    try:
        for frame in demo_frames(args.duration, args.rate):
            if frame is not None:
                predictor.push(frame)
                demo_time = frame.timestamp
            else:
                demo_time += 1.0 / args.rate
            # The demo clock is deterministic; wall-clock time during a
            # simulated dropout would hide the predictor behavior.
            estimate = predictor.estimate(demo_time)
            if estimate is None:
                continue
            line = json.dumps(estimate.to_dict(), separators=(",", ":"))
            print(line, flush=True)
            if output:
                output.send(estimate)
            time.sleep(1.0 / args.rate)
    except BrokenPipeError:
        return 0
    finally:
        if output:
            output.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
