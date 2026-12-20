# Driver4VR native C++20 engine

This directory contains the only maintained Driver4VR runtime. The previous Python application, tests, training scripts and model artifacts are archived in ../legacy/; none are required to build or run this engine.

## Implemented C++ baseline

- Metric 16-bit DepthFrame and PGM P2/P5 loading.
- Kinect-size frames: sparse 3D point cloud, cached RANSAC floor plane and up to two vertical room planes, with wall removal based on real surface width / height / occupancy.
- Depth-adaptive 3D clustering in metric camera coordinates; physical width / height / depth are used to reject room fragments rather than selecting the largest 2D blob.
- Small synthetic and non-Kinect frames retain the inexpensive 2D component fallback.
- Live Kinect v1 DEPTH_MM capture through the existing vendored libfreenect source.
- OpenCV depth viewer with callback-measured capture FPS and render/frame-age diagnostics.
- Snapshot and continuous Depth recording with per-frame metadata.
- Kinect factory intrinsics saved per recording and deterministic sequence playback.
- Geometry-based head proposal and up to two unordered hand candidates from the selected 3D person mask, including raised hands and nearby detached arm components.
- Camera-space XYZ in metres from median local depth and calibration intrinsics.
- Explicit anatomical hand calibration, 3D temporal association and ambiguity handling.
- TrackedPoint / TrackedHead contracts and timestamp-aware One Euro filtering.
- Bounded prediction, confidence decay, outlier rejection and short-gap reacquisition.
- Integrated DepthTrackingPipeline used by the live viewer and offline inspector.

These are implementation baselines, not a claim of production tracking accuracy. Real Kinect recordings are still required to validate the detector, calibration, hand crossings, occlusions, jitter and latency. Moving Python into legacy/ archives the old application; it does not mean all former features are already ported. Native JSON/UDP output, configuration UI, optional ONNX models, Windows capture, and BodySolver/IK remain separate C++ tasks tracked in PLAN.md.

## Hybrid architecture

The runtime is geometry-first and CPU-first. C++/Depth geometry discovers the person/head/hand candidates and computes positions. The temporal layer maintains tracks and anatomical hand identity.

Optional model stages are planned through ONNX Runtime:

- Compact depth-only CNN for head yaw/pitch/roll on a cropped head ROI.
- A2J for 3D hand/finger joints on cropped hand ROIs after geometric hand discovery.
- Lightweight gesture classifier only if geometric gesture features are insufficient.

Neural inference is never required for the geometry-only mode. CUDA is optional and should be enabled only when the actual model/ROI benchmark shows a repeatable speed or quality benefit. PCL/Open3D remain research tools, not core dependencies.

## Linux / CachyOS dependencies

    sudo pacman -S --needed clang lld cmake ninja pkgconf libusb opencv

Install Kinect udev permissions:

    sudo install -Dm644 third_party/libfreenect/platform/linux/udev/51-kinect.rules /etc/udev/rules.d/51-kinect.rules
    sudo udevadm control --reload-rules
    sudo udevadm trigger

Unplug and reconnect Kinect after installing the rule. Close other Kinect programs before running the viewer.

## Build with Clang

Run from the repository root:

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-engine-clang \
      -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld"
    cmake --build build/cpp-engine-clang -j"$(nproc)"
    ctest --test-dir build/cpp-engine-clang --output-on-failure

## Live viewer

    ./build/cpp-engine-clang/driver4vr_kinect_viewer

- R: start/stop continuous recording.
- S: save a single PGM frame.
- C: begin hand identity calibration.
- 1 or 2: identify which numbered candidate is anatomical LEFT.
- Q / Esc: quit.

A recording contains 16-bit PGM depth frames, camera_intrinsics.txt, and recording.csv with sensor and monotonic timestamps.

## Offline sequence inspection

    ./build/cpp-engine-clang/driver4vr_depth_sequence_inspect recordings/kinect-<session-id>

Add --loop to repeat. The inspector reports scene plane count, whether floor geometry is valid, selected person size in metres, head proposal, unordered hand candidates, confidence and XYZ for every recorded frame. Run it against a complete recording before tuning thresholds:

    ./build/cpp-engine-clang/driver4vr_depth_sequence_inspect recordings/kinect-<session-id> > tracking-report.txt

## Architecture rules

- Capture, preprocessing, detection, association, temporal filtering and output stay separate.
- No mandatory Python, CUDA or neural-runtime dependency.
- Geometry owns full-frame candidate discovery; neural models refine cropped ROIs only.
- Anatomical left/right identity comes from explicit calibration and 3D temporal association, never image halves.
- Head orientation confidence remains separate from head position confidence.
- Body reconstruction and IK remain downstream of validated head + hand tracking.

## Third-party code

The live capture adapter builds the repository's existing OpenKinect libfreenect source. Its upstream notices and licences remain in third_party/libfreenect/.
