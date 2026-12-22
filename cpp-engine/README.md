# Driver4VR native C++20 engine

> **Sensor policy: depth-first, USB-aware.** Metric Depth is the required primary stream. An additional IR video stream may be evaluated as an opt-in feature only after USB bandwidth/stability measurements and evidence that it improves tracking; keep it disabled by default. RGB is not used for now. Kinect v1 can pair Depth with one video mode (RGB or IR), but RGB and IR must not be started together. Do not replace Depth with an IR-only runtime. Keep `DepthTrackingPipeline` as the geometric baseline. Measure FPS, dropped frames, frame age/latency and USB errors before enabling any additional stream.


This directory contains the only maintained Driver4VR runtime. The previous Python application, training code, tests and model artifacts are archived under `../legacy/`; none are required to build or run this engine.

## Implemented baseline

### Capture and replay
- Metric 16-bit `DepthFrame` and PGM P2/P5 loading.
- Live Kinect v1 `DEPTH_MM` capture through vendored libfreenect on Linux.
- OpenCV viewer with capture FPS and frame-age diagnostics.
- PGM snapshots and continuous recording with sensor and monotonic timestamps.
- Kinect factory intrinsics stored per session.
- Deterministic PGM sequence playback and an offline sequence inspector.

### Geometry and proposals
- Kinect-size frames: sparse 3D point sampling and camera-space back-projection.
- Cached RANSAC floor plane and up to two plausible vertical room planes.
- Wall removal constrained by physical extent and occupancy checks.
- Depth-adaptive metric 3D clustering and full-resolution component expansion.
- Person selection based on physical geometry and size scoring, not largest 2D area alone.
- Physical width, height and depth metrics for the selected component.
- 3D vertical head profile (cap / neck / shoulders) with a diagnostic, safe 2D fallback.
- Up to two unordered hand proposals from the selected person mask, including raised-arm regions and nearby compatible detached components.

### Temporal tracking
- Camera-space XYZ in metres from median local depth and session intrinsics.
- Explicit H1/H2 calibration for anatomical LEFT/RIGHT assignment.
- 3D temporal association with ambiguity handling.
- Timestamp-aware One Euro filtering, bounded prediction, confidence decay, outlier gating and short-gap reacquisition.
- `TrackedPoint` / `TrackedHead` result types and an integrated `DepthTrackingPipeline`.

These are implementation baselines, not a claim of production tracking accuracy. A pair of hand proposals is not proof of correct palm localization or anatomical identity on every frame.

## Real recording verification

The repository includes a real 732-frame, 640×480 Kinect recording under `../recordings/`. On the C++ replay from the 20 December 2026 CI run:

| Metric | Result |
| --- | ---: |
| Frames processed | 732 / 732 |
| Selected person | 725 / 732 (99.04%) |
| Head proposal | 725 / 732 (99.04%) |
| Two hand proposals | 725 / 732 (99.04%) |
| 3D head profile used | 535 / 732 (73.09%) |

Seven frames lose the person selection. Head profile fallback is intentional when the 3D profile is not reliable. See [`../recordings/README.md`](../recordings/README.md) and the current [roadmap](../PLAN.md) for limitations and the next validation steps.

## Build on CachyOS / Arch Linux

```sh
sudo pacman -S --needed clang lld cmake ninja pkgconf libusb opencv
```

Install Kinect udev permissions:

```sh
sudo install -Dm644 third_party/libfreenect/platform/linux/udev/51-kinect.rules /etc/udev/rules.d/51-kinect.rules
sudo udevadm control --reload-rules
sudo udevadm trigger
```

Unplug and reconnect Kinect after installing the rule. Close other Kinect programs before running the viewer.

## Build with Clang

Run from the repository root:

```sh
CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-engine-clang \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
cmake --build build/cpp-engine-clang -j"$(nproc)"
ctest --test-dir build/cpp-engine-clang --output-on-failure
```

## Live viewer

```sh
./build/cpp-engine-clang/driver4vr_kinect_viewer
```

- R: start/stop continuous recording.
- S: save a single PGM frame.
- C: begin hand identity calibration.
- 1 or 2: identify which numbered candidate is anatomical LEFT.
- Q / Esc: quit.

A recording contains 16-bit PGM depth frames, `camera_intrinsics.txt`, and `recording.csv` with frame index and timestamps.

## Offline sequence inspection

```sh
./build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
  recordings/kinect-<session-id> > tracking-report.txt
```

The inspector reports scene plane count, floor geometry validity, selected-person dimensions, head profile diagnostics, head proposal, unordered hand candidates, confidence and XYZ for every frame.

## Verify human presence in all recordings

Every recording directory with `recording.csv` must include `person_presence.csv`. The current validator checks annotated positive/negative frames, physical bounds on positive frames and total person-detection coverage.

```sh
python3 tools/verify_person_recordings.py \
  --inspector build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
  --recordings recordings \
  --reports build/kinect-recording-reports \
  --min-body-detection-ratio 0.95
```

The command returns non-zero if an annotation fails, the selected person has invalid/out-of-range dimensions on a positive frame, or total `body=yes` coverage is below 95%. It writes a full frame report and summary under the reports directory.

CI builds and tests with GCC and Clang. The Clang job additionally replays all annotated recordings and uploads the per-frame diagnostics artifact. Add labels and ranges as documented in [`../recordings/README.md`](../recordings/README.md).

## Offline recording GUI (no Kinect required)

The recording viewer replays a saved PGM session through the same native C++ detector and tracking pipeline. It needs OpenCV, saved camera_intrinsics.txt and the recording folder; it does not open a USB device or initialize libfreenect.

For a machine that has no Kinect or libfreenect development package, build only the offline target:

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-recording-viewer \
      -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DDRIVER4VR_BUILD_KINECT_VIEWER=OFF \
      -DDRIVER4VR_BUILD_RECORDING_VIEWER=ON
    cmake --build build/cpp-recording-viewer --target driver4vr_recording_viewer -j"$(nproc)"

Launch the saved session:

    ./build/cpp-recording-viewer/driver4vr_recording_viewer \
      recordings/kinect-1797746161537

Keyboard controls:

- SPACE: play / pause.
- N: next frame.
- R: restart from frame one (the temporal pipeline is reset too).
- + / -: increase / decrease playback speed.
- O: toggle the detection overlay.
- D: show/hide raw hand candidates when anatomical IDs are usable.
- A: enter / leave landmark annotation mode (playback pauses on entry).
- E: replay the entire recording and export a complete report.
- Q / Esc: quit.

In the tracking overlay, `L/R OBS` marks a directly observed hand and `L/R PRED` marks a predicted hand. A lost hand gets no marker. If anatomical IDs are unavailable or uncertain, only neutral `RAW H1/H2` proposals are shown; they are not left/right assignments.

The live viewer, recording viewer and report export accept `--robust-depth` (off by default). For Kinect-size frames it uses a measured neighbouring pixel only when four local neighbours agree and the 3D segmentation seed is missing or an isolated outlier. The raw depth frame, recordings and skeleton input are unchanged; there is no cross-frame buffering.

### Manual head and hand landmark annotation

Press **A** to annotate the currently displayed depth frame. The image is shown at native resolution so mouse clicks map directly to 640×480 depth pixels. The selected landmark is written immediately to `landmarks.csv` in the recording folder (or to the path passed with `--landmarks PATH`).

| Key | Action |
| --- | --- |
| H | Select `head_center` |
| L | Select the anatomical left hand |
| T | Select the anatomical right hand |
| TAB | Toggle left / right hand |
| 0–9 | Select hand landmark index 0–9 |
| [ / ] | Previous / next hand landmark (0–20) |
| Mouse left click | Mark the selected landmark visible at this pixel |
| I | Mark the selected landmark occluded / not visible |
| C | Clear the selected landmark for this frame |
| S | Save labels explicitly (labels are also auto-saved after edits) |

Each hand uses a 21-point layout: wrist (0), then thumb (1–4), index (5–8), middle (9–12), ring (13–16) and pinky (17–20), from proximal to distal. The GUI stores pixel coordinates, a local median depth sample when available, and camera-space XYZ derived from the session intrinsics. A visible pixel annotation with invalid depth remains in the CSV but has no 3D coordinate. Occluded points are distinct from unlabelled points.

The CSV is a manually curated dataset, not detector output. Label only frames you have inspected; the selected side is the anatomical side you chose, not whichever side appears on the screen. Existing labels are loaded when the recording opens, and editing one point does not erase labels from other frames.

Validate annotations before training:

```sh
python3 tools/validate_landmark_annotations.py recordings/kinect-1797746161537
```

Use `--require-complete-hands` when at least one frame has all 21 points for both hands.

The overlay displays the selected person's 2D bounding box, the filtered head position, unordered H1/H2 hand proposals, person-presence status, floor/scene geometry, physical component dimensions and head-profile/fallback stage. H1/H2 are detector candidate order, not anatomical LEFT/RIGHT identities.

## Full report export

Press E in the GUI to create:

    recording-reports/kinect-1797746161537/frame-report.csv
    recording-reports/kinect-1797746161537/summary.md

The CSV has one row per source frame and contains person detection, selected-component bounds and area, floor validity, plane count, physical width/height/depth, head observed/predicted/lost state, head profile diagnostics and pixel/3D/confidence values for up to two unordered hand candidates.

The same report can be created without opening a GUI:

    ./build/cpp-recording-viewer/driver4vr_recording_viewer \
      --export-report-only recordings/kinect-1797746161537 \
      --report-dir build/kinect-cpp-report

This export replays all source frames from the beginning with a fresh temporal pipeline. It does not depend on the position where the GUI playback is paused.

For detailed OnlyKinect fitting diagnostics, build the offline viewer with trace support enabled (it is **off by default**):

```sh
CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-recording-trace \
  -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDRIVER4VR_BUILD_KINECT_VIEWER=OFF \
  -DDRIVER4VR_BUILD_RECORDING_VIEWER=ON \
  -DDRIVER4VR_ENABLE_ONLYKINECT_TRACE=ON
cmake --build build/cpp-recording-trace --target driver4vr_recording_viewer -j"$(nproc)"
./build/cpp-recording-trace/driver4vr_recording_viewer \
  --export-report-only recordings/kinect-1797746161537 \
  --report-dir build/kinect-trace-report --onlykinect-trace
```

This writes `onlykinect-trace.jsonl` beside the CSV report, with one JSON object per source frame. It includes upstream estimator decisions and fitting diagnostics; use it to correlate expensive frames with full/fast fitting paths, body turning, limb state and fit inputs. Trace generation adds CPU work and memory/file output, so use it only for offline profiling, not the normal live runtime. A build without the CMake option rejects `--onlykinect-trace` instead of silently producing an empty file.

## Architecture rules

- Capture, preprocessing, detection, association, temporal filtering and output stay separate.
- No mandatory Python, CUDA or neural-runtime dependency.
- Geometry owns full-frame candidate discovery; neural models refine cropped ROIs only.
- Anatomical left/right identity comes from explicit calibration and 3D temporal association, never image halves.
- Head orientation confidence remains separate from head position confidence.
- Body reconstruction and IK remain downstream of validated head + hand tracking.

## Third-party code

The live capture adapter builds the repository's existing OpenKinect libfreenect source. Its upstream notices and licences remain in `../third_party/libfreenect/`.
