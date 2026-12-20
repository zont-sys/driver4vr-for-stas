# C++ tracking engine foundation

Native C++20 development path. The Python application remains intact as a reference and experiment environment.

## Implemented milestone

- Dependency-free C++20 core.
- 16-bit metric depth frame representation (zero is invalid).
- Offline PGM depth playback: P2 ASCII and P5 binary, 8/16-bit.
- 8-connected depth components with a local depth-edge guard.
- Approximate pinhole back-projection to metres.
- CTest unit test and JSON diagnostic executable.

This is not yet a head/hand tracker. Components are anonymous candidates, not anatomical labels. Live Kinect capture, left/right identity, head orientation and VR output are not implemented in this milestone.

## Build on Linux / CachyOS

    cmake -S cpp-engine -B build/cpp-engine -DCMAKE_BUILD_TYPE=Release
    cmake --build build/cpp-engine -j
    ctest --test-dir build/cpp-engine --output-on-failure

## Inspect a frame

Export a Kinect depth frame as 16-bit PGM with pixel values in millimetres:

    ./build/cpp-engine/driver4vr_depth_inspect depth-frame.pgm

Output includes component area, image centre, median depth and approximate 3D centre. Default camera intrinsics are provisional; calibrate them before treating positions as accurate.

## Architecture rules

- Capture, preprocessing, detection, temporal tracking and output are separate layers.
- No mandatory neural runtime or CUDA dependency in the native core.
- Anatomical left/right identity must come from calibration and temporal association, never image halves.
- Head orientation stays unavailable until a validated estimator supplies it.
- Python/PyTorch remains the training environment; ONNX Runtime may be added as an optional inference backend.
