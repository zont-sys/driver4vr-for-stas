# Driver4VR native C++ engine

The native runtime is written in C++20. The existing Python application remains available for model training, experiments, and comparison; it is not removed or replaced.

## Current native milestones

- Dependency-free C++20 depth-frame core.
- 16-bit metric depth frames (zero means no depth return).
- Offline PGM loading: P2 ASCII and P5 binary, 8/16-bit.
- 8-connected depth components with a local depth-edge guard.
- Approximate pinhole back-projection to metres.
- CTest unit test and JSON diagnostic executable.
- Live Kinect v1 depth capture through the repository's existing vendored libfreenect source.
- OpenCV depth viewer with a colour-mapped 640x480 millimetre stream, callback-measured capture FPS, render-preparation time, and callback-to-display frame age.
- Saving individual raw 16-bit depth frames as PGM for repeatable offline analysis.
- Deterministic lexicographical playback of PGM depth-frame directories, including EOF/rewind/loop handling and consistent-dimension validation.
- Per-recording camera intrinsics saved from the connected Kinect's libfreenect factory calibration and loaded by the sequence inspector.
- Offline sequence inspector that runs the current depth-component extractor on every recorded frame and loads per-recording Kinect intrinsics.
- Common tracked-point/head output records with semantic IDs, confidence, monotonic timestamps, and observed/predicted/lost states.
- Timestamp-aware One Euro position filtering, confidence-decayed short-term prediction, expiry, and gross-outlier rejection.
- Body-relative geometric head proposal, full-height unordered hand candidates, calibrated 3D coordinates, and a calibrated left/right hand association stage.
- A single `DepthTrackingPipeline` combining detection, head filtering, hand identity tracking, and observed/predicted/lost state output.

The viewer is a capture/debugging tool, not a head/hand tracker. It does not infer anatomical left/right, head orientation, gestures, or body pose. Those stages will be implemented and validated separately against real Kinect recordings.

## Linux / CachyOS dependencies

Install the native build dependencies:

    sudo pacman -S --needed clang lld cmake pkgconf libusb opencv

The project compiles the already-vendored source under `third_party/libfreenect`; a separate system libfreenect package is not required.

Install the upstream Kinect v1 udev rules so the current user can access the USB camera:

    sudo install -Dm644 third_party/libfreenect/platform/linux/udev/51-kinect.rules /etc/udev/rules.d/51-kinect.rules
    sudo udevadm control --reload-rules
    sudo udevadm trigger

Unplug and reconnect the Kinect after installing the rules. The Kinect should use its external power adapter and a USB 2.0 port where available. Close other applications that might already own the camera interface.

## Configure and build with Clang

Use a fresh build directory when changing compilers or enabling C in a project that was previously configured as C++-only:

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-engine-clang-viewer -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
    cmake --build build/cpp-engine-clang-viewer -j$(nproc)
    ctest --test-dir build/cpp-engine-clang-viewer --output-on-failure

The live viewer executable is:

    ./build/cpp-engine-clang-viewer/driver4vr_kinect_viewer

Optional arguments:

    ./build/cpp-engine-clang-viewer/driver4vr_kinect_viewer --device-index 0 --min-mm 500 --max-mm 4500

Press **S** to save the current depth frame. Files are written under `recordings/kinect-<session-id>/` as 16-bit binary PGM images in millimetres. They can be inspected with:

    ./build/cpp-engine-clang-viewer/driver4vr_depth_inspect recordings/kinect-<session-id>/depth_000001.pgm

Press **Q** or **Esc** to close the viewer. Invalid depth pixels are shown as black. The displayed Capture FPS is counted in the libfreenect depth callback, not inferred from GUI refreshes. Render time is host-side colourisation/render preparation time, and frame age is the time elapsed since the callback delivered that frame. These measurements do not represent calibrated sensor-to-display latency.

## Live head/hand viewer controls

The live viewer now runs the geometric head/hand pipeline and draws the head plus hand candidates/tracks on the depth-colour image.

- Press \`C\` to begin hand identity calibration.
- The two unordered candidates are labelled \`H1\` and \`H2\`.
- Press \`1\` when \`H1\` is your anatomical LEFT hand, or \`2\` when \`H2\` is your anatomical LEFT hand. The other candidate becomes RIGHT.
- After calibration, the overlay shows \`LEFT\` and \`RIGHT\`. A question mark indicates a predicted rather than directly observed position.
- If the tracks become ambiguous after a longer disappearance, do not trust a guessed identity; calibrate again with \`C\`.

## Recorded depth sequence playback

The sequence reader consumes every `.pgm` file in a directory in lexicographical filename order. The Kinect viewer already writes zero-padded names such as `depth_000001.pgm`, preserving capture order. It also writes `camera_intrinsics.txt`, derived from libfreenect's device-specific factory camera-to-world calibration. The sequence inspector loads this file automatically. Every frame must have the same dimensions; a mismatch is reported instead of being silently accepted. If calibration metadata is absent, the inspector warns and falls back to provisional intrinsics.

Inspect all frames without connecting the Kinect:

    ./build/cpp-engine-clang-viewer/driver4vr_depth_sequence_inspect recordings/kinect-<session-id>

Repeat the sequence until stopped (Ctrl+C):

    ./build/cpp-engine-clang-viewer/driver4vr_depth_sequence_inspect recordings/kinect-<session-id> --loop

The tool prints one line per frame with its filename, dimensions, connected-component count, and largest component's XYZ position. When recorded calibration metadata is present, the projection uses the saved Kinect intrinsics. This is a deterministic offline diagnostic, not yet a real-time GUI player or a head/hand detector.

## C++ core without the live viewer

On platforms without the live Linux viewer dependencies, the dependency-free core can still be built:

    cmake -S cpp-engine -B build/cpp-engine-core -DDRIVER4VR_BUILD_KINECT_VIEWER=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build/cpp-engine-core -j
    ctest --test-dir build/cpp-engine-core --output-on-failure

## Head and hand tracking pipeline (geometry baseline)

\`DepthAnchorDetector\` builds a mask from the largest valid connected depth component. The head proposal is estimated from the upper central cap relative to that person's silhouette. Hand proposals are drawn from separated silhouette-boundary extremities across the full usable height, including the area above the head. The hand candidates are intentionally **unordered**; no left/right label is assigned from screen halves.

Each candidate uses the median depth of its local support pixels and the calibration intrinsics to calculate camera-space XYZ in metres (+X right, +Y down, +Z forward). The live viewer saves factory intrinsics from libfreenect into every recording folder.

\`HandIdentityTracker\` requires an explicit calibration call with known anatomical left and right hand positions. It associates unordered candidates with 3D constant-velocity predictions. If the assignment is ambiguous, it reports that state and withholds a speculative swap. After both tracks expire, explicit recalibration is required before identities are trusted again.

\`DepthTrackingPipeline\` combines these pieces and returns one head point plus left/right hand points with confidence and \`observed\` / \`predicted\` / \`lost\` states. Head orientation is intentionally absent. This is a geometric baseline and still requires evaluation on the user's actual Kinect recordings; synthetic tests do not establish real-world detection quality.

## Tracking result contract and temporal filter

The shared result type is in \`include/driver4vr/tracking_types.hpp\`. A \`TrackedPoint\` carries a semantic ID (\`head\`, \`left_hand\`, \`right_hand\`), Kinect optical camera-space XYZ in metres (+X right, +Y down, +Z forward), position confidence, monotonic timestamp in nanoseconds, and state (\`observed\`, \`predicted\`, \`lost\`). \`TrackedHead\` keeps optional orientation and orientation confidence separate from head-position confidence; no orientation is claimed unless a valid quaternion and confidence are supplied.

\`TemporalPointTracker\` filters one already-identified semantic track. It uses a timestamp-aware One Euro filter, speed-limited short-term prediction, exponential confidence decay, a bounded prediction horizon, a distance/velocity gate for implausible measurement jumps, and a capped first-step blend when a point is reacquired after a short lost interval. Very long gaps start a fresh track. It does not discover candidates or decide which hand is anatomically left/right. Create one tracker per semantic ID after identity has been established by a separate association stage.

## Performance notes

- The depth callback reuses its frame buffer after the first frame instead of assigning a fresh vector on every capture.
- Capture FPS is measured at callback arrival, independently of the OpenCV window refresh rate.
- Keep the capture callback short; image conversion, drawing, and disk writes stay outside it.

## Architecture rules

- Capture, preprocessing, detection, temporal tracking, and output remain separate layers.
- No mandatory neural runtime or CUDA dependency in the geometry core.
- Anatomical left/right identity must come from calibration and temporal association, never image halves.
- Head orientation stays unavailable until a validated estimator supplies it.
- Python/PyTorch remains the training environment; ONNX Runtime may later be added as an optional inference backend.

## Third-party code

The live capture adapter builds the repository's existing OpenKinect libfreenect source (dual-licensed Apache-2.0 or GPL-2.0). Its original licence and contributor notices are preserved under `third_party/libfreenect/`.
