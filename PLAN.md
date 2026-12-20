# Driver4VR C++20 roadmap

## Project direction

The maintained application is a native C++20 Kinect 360 tracking engine. The old Python application, tests, scripts, datasets documentation, and model artifacts are archived under legacy/. Python is not a runtime dependency.

The selected architecture is hybrid tracking:

- classical computer vision and depth geometry are responsible for full-frame discovery and the primary runtime path;
- temporal tracking maintains stable object identity and suppresses sensor jitter;
- small neural models may refine only the tasks where measured real-camera results show a repeatable benefit;
- every neural model is optional and runs through ONNX Runtime in C++.

Do not force a neural network to solve every stage. Do not make CUDA mandatory.

## Runtime architecture

    Kinect 360
      -> libfreenect capture adapter
      -> DepthFrame (uint16 millimetres + monotonic timestamp)
      -> depth preprocessing / segmentation
      -> geometric candidate detection
           +-> head candidate -> calibrated XYZ
           +-> hand candidates -> calibrated XYZ
      -> temporal tracking + anatomical identity association
      -> head + left-hand + right-hand result
      -> later: VR / UDP output

Optional refiners attach after geometry has found an object or ROI:

- Head: a compact depth-only CNN estimates Yaw / Pitch / Roll (or quaternion) from a head ROI. Position remains geometry-based; orientation confidence is separate.
- Hands: A2J is evaluated on cropped hand ROIs to estimate 3D hand joints/fingers. A2J is not the full-frame hand detector and does not replace temporal left/right association.
- Gestures: start with geometric features (finger distances, joint angles, palm openness); add a compact classifier only if geometric rules are insufficient.

## C++ technology choices

| Technology | Responsibility | Status |
|---|---|---|
| C++20 | Runtime, capture, tracking and output | Primary language |
| Clang / GCC | Compilers | Both supported |
| CMake / CTest | Build and native tests | In use |
| libfreenect | Kinect v1 USB/depth capture and factory calibration | Vendored, reused |
| OpenCV | Depth image processing, contours/morphology and viewer | Viewer in use; detector improvements planned |
| Eigen | Rotation/linear algebra | Candidate dependency; add only when useful |
| One Euro Filter | Low-jitter point output with speed response | Implemented baseline |
| Kalman Filter | Motion prediction / data association | Evaluate alongside One Euro on recordings |
| ONNX Runtime | Optional C++ neural inference | Planned, never required for geometry-only mode |
| A2J | Optional 3D hand joints on cropped Depth ROIs | Evaluation planned |
| PCL / Open3D | Point-cloud experiments and offline analysis | Research-only; not core runtime dependencies |

The current C++ core uses compact project-owned point/math types. Do not add Eigen, PCL, or Open3D just because they are available; add a library only when it solves a measured problem.

## Performance policy

- Keep the geometry-only runtime CPU-first and independent of CUDA.
- Do not load neural models while idle. Load an optional model only when its stage is enabled.
- Prefer one active GPU model at a time on the GTX 1650 Mobile; release it when the stage is disabled.
- Use ONNX Runtime CUDA Execution Provider only if benchmarks show a benefit over CPU for the actual ROI and model size.
- Measure capture FPS, preprocessing, detection, association, inference, and end-to-end frame age separately.
- Initial optimization goals (not measured results): depth preprocessing around 1–3 ms/frame and geometric candidate detection around 2–5 ms/frame on the target machine. Actual capture rate is set by Kinect mode/USB stability and must be measured.

## Current implementation

### Native foundation

- [x] Isolated C++20 project under cpp-engine/; Python source is moved to legacy/.
- [x] DepthFrame in millimetres and PGM P2/P5 loading.
- [x] 8-connected depth components with a local depth-edge guard.
- [x] Live Linux Kinect v1 capture and OpenCV viewer using existing third_party/libfreenect.
- [x] 16-bit PGM snapshots and continuous recording with frame timestamps in recording.csv.
- [x] Deterministic recorded-depth sequence playback and sequence inspector.
- [x] Per-session Kinect factory intrinsics saved and restored by the offline inspector.
- [x] Common TrackedPoint / TrackedHead result types, confidence and observed/predicted/lost states.
- [x] Timestamp-aware One Euro filter, bounded prediction, confidence decay, outlier gating and short-gap reacquisition.
- [x] Geometric head proposal and up to two unordered hand candidates; candidate search includes raised-arm regions and nearby detached depth components.
- [x] Candidate XYZ from median local depth and session intrinsics.
- [x] Explicit H1/H2 anatomical calibration and 3D motion-based LEFT/RIGHT association.
- [x] Integrated DepthTrackingPipeline and live viewer overlay.

These are code baselines. Do not label tracking quality as complete until it is validated on real Kinect sequences.

### Real-device review: uploaded Depth Viewer frame (2026-12-20)

- The uploaded `image.png` shows a person in a raised-arm pose, but the live overlay does not give a clearly verifiable head + two-hand result. A single screenshot is a diagnostic clue, not enough to determine exact candidate positions or tracking accuracy.
- The current detector selects the first component after `find_depth_components()` sorts components by descending area. This is effectively a largest-eligible-component choice; it has no explicit calibrated focus point, foreground/background model, or human-shape plausibility score. A large wall/floor/background component can therefore compete with or displace the person.
- Next detector-polish task: inspect and score multiple component candidates using depth/focus constraints, image-space bounds, 3D extent, human-silhouette plausibility and temporal continuity. Never rely on image centre or largest area alone as the final identity rule.
- Keep raised-arm components eligible, but attach them only when their 3D depth and spatial relation to the selected torso/head component are plausible.
- Add regression fixtures where the background is larger than the person, the background has depth gradients, and raised hands form detached components. Keep the synthetic tests separate from claims about real-device accuracy.
- Before tuning thresholds, collect a short real Kinect recording with both arms down, both arms raised, and a brief hand crossing. Inspect the raw PGM sequence and component statistics; do not infer 3D accuracy from the colorized viewer alone.

The uploaded frame reports about 29 capture FPS, 18.87 ms for the complete viewer render path, and 18.90 ms frame age. These are values visible in one screenshot, not a controlled benchmark; the render timer currently includes more than geometry detection, so add per-stage timings before comparing them with the 1–3 ms / 2–5 ms optimization goals.


## Primary milestone: head + both hands

This is the priority before body reconstruction, full skeleton completion or IK.

1. Head detection on Depth
   - Improve the current body-relative head proposal using silhouette geometry, depth discontinuities, shape/size constraints and temporal continuity.
   - Make it robust to user position, body scale, head rotation, hair/clothing noise and raised arms.
   - Keep head position confidence independent from head orientation confidence.
   - Geometry supplies position; a small CNN may later estimate orientation from a cropped head ROI.

2. Both hands, including above-head poses
   - Search the entire valid upper-body workspace; never impose a fixed below-head ROI.
   - Combine depth segmentation, contours, compactness/shape, wrist and forearm context.
   - Keep left/right labels out of the full-frame detector; return unordered candidates first.
   - Handle hands near the face/torso, bent elbows, overlap, partial depth holes and hands leaving/re-entering the field of view.
   - A2J may refine a selected hand crop after candidate discovery.

3. Calibrated 3D coordinates
   - Keep source depth in millimetres; output XYZ in metres.
   - Validate factory intrinsics and coordinate conventions against known physical targets at several distances and image locations.
   - Reject invalid/zero depth and implausible 3D points.
   - Record the calibration used for every sequence.

4. Stable anatomical LEFT/RIGHT IDs
   - Use a clear calibration pose to bind anatomical identity to the two initial hand tracks.
   - Associate subsequent unordered candidates using 3D position, velocity, depth, track history and motion gates.
   - Never use image halves, screen X alone, mirroring, or candidate vector order to determine anatomy.
   - During crossings/overlap, predict briefly. If two assignments are similarly plausible, report ambiguity rather than swapping IDs.
   - After a long loss, request recalibration instead of guessing.

5. Jitter, missing frames and reacquisition
   - Retain One Euro for output smoothing; evaluate a Kalman filter for motion state and association.
   - Use timestamps, bounded velocity and a short prediction horizon.
   - Decay confidence while predicted; transition explicitly through observed/predicted/lost.
   - Reject outliers, prevent teleportation, and blend carefully on short-gap reacquisition.
   - Measure stationary jitter, motion lag, dropped frames, reacquisition time and CPU use on recordings and live Kinect.

### Acceptance criteria

- One head and two semantic hand tracks with calibrated XYZ, timestamp, confidence and explicit tracking state.
- Raised hands remain in the detector's search space, even when detached from the torso in Depth.
- Anatomical IDs remain stable through ordinary crossings; ambiguous overlap is reported, not guessed.
- Short occlusions do not cause large jumps; stale tracks expire after a bounded time.
- Quality claims use real Kinect recordings and live-device sessions. Synthetic CTest fixtures are regression tests only.
- Head orientation is evaluated separately from head position.
- Body reconstruction and IK remain postponed until all five items above pass on real recordings.

## Hybrid refiners — only after the geometric baseline

1. Head orientation model
   - Collect/prepare real labelled Kinect Depth head-pose data.
   - Train a compact depth-only model for yaw/pitch/roll or quaternion.
   - Export ONNX and run through optional ONNX Runtime in C++.
   - Validate by subject/session split; do not treat synthetic-only metrics as real accuracy.
   - Keep geometric position and model orientation as separate sources with separate confidence.

2. A2J hand model
   - First detect and crop a hand ROI geometrically.
   - Convert crop/depth normalization to A2J's expected input.
   - Run inference through ONNX Runtime if export/operator support is viable.
   - Compare 3D joint error and latency against the geometric palm/hand baseline.
   - Keep A2J optional and do not let it assign anatomical left/right IDs.

3. Gesture recognition
   - Implement deterministic geometric features first.
   - Add an optional small classifier only for gestures that cannot be separated reliably by rules.

## After head + hands are reliable

- [ ] Connect validated head and hand outputs to a stable C++ output contract and VR/UDP bridge.
- [ ] Reconstruct shoulders, elbows, torso, pelvis and legs mathematically; clearly mark estimated joints.
- [ ] Add arm IK only after the tracked anchors pass acceptance criteria.
- [ ] Add Windows capture adapter as a separate backend after Linux stability.


## C++ migration backlog from legacy/

Moving Python into legacy/ archives it; it does not mean every former feature already has a native replacement. The following work remains on the C++ roadmap:

- [ ] Port the old JSON pose schema and UDP output as a native C++ module, preserving compatibility where possible.
- [ ] Port user calibration/profile settings and a small native configuration interface. Keep the OpenCV viewer as a debugging tool, not the final UI.
- [ ] Add optional ONNX Runtime integration for the depth-only head-orientation model and A2J hand-ROI model. The archived Python weights are not assumed to be ONNX-compatible; export/retrain and validate them separately.
- [ ] Add geometric gesture features and only then, if justified, an optional gesture classifier.
- [ ] Port body proportions, BodySolver and arm IK only after the five head + hands acceptance criteria have passed on real recordings.
- [ ] Add the Windows Kinect SDK v1 capture adapter after the Linux C++ backend is stable.
- [ ] Keep all runtime capture, tracking, inference, output and application UI in C++; no Python module may be required to launch or operate the app.

The legacy Python implementation remains read-only reference material. New runtime features belong in cpp-engine/.
