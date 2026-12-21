# Code provenance and integration audit

This register separates upstream code, project-owned integration, and material whose origin still needs verification. A successful build is not proof that borrowed code is correctly adapted, legally distributable, accurate on Kinect v1, or performant on the target PC.

## Verified vendored code

### OnlyKinect

- Upstream: https://github.com/Adixqa/OnlyKinect
- Pinned revision: `e93796bc266ad668b907632aa0740106f5613ed2`
- License: MIT; original notice retained at `third_party/onlykinect/LICENSE`.
- Compared local files against the exact upstream revision: `Humanoid.cpp`, `HumanoidDetector.cpp`, `SkeletonEstimator.cpp`, `Humanoid.h`, `HumanoidDetector.h`, `SkeletonEstimator.h`, `Trace.h`, `TraceSettings.inc`, `KinectFrames.h`, and `CudaAccel.h`. Nine files remain byte-for-byte identical. `TraceSettings.inc` was added on 2026-12-21 from the pinned revision because the optional upstream trace build includes it.
- Documented local patch in `SkeletonEstimator.cpp`: removed the `predicted` `fitLimb` start because `run.d1/d2` are initialized from `spec.d1Pred/d2Pred` immediately before fitting, making `current` and `predicted` the same pose with the same step size. The duplicate invoked `SearchLimb` again without changing the selected result. The 732-frame trace contained 880 exact duplicate pairs (one per limb on 220 full-fit frames); the predicted start was never selected. Replay output equality and CI validation are required before accepting the optimization.
- Integration is project-owned: CMake builds only the CPU algorithm sources; Driver4VR supplies its existing Kinect v1 Depth frames and calibrated intrinsics through `OnlyKinectSkeletonAdapter`. The upstream capture backends, GUI, recording stack, and CUDA implementation are not used.
- Do not silently edit the vendored upstream files. Put Driver4VR-specific behavior in the adapter or a clearly documented patch, preserve the MIT notice, and re-check the diff against the pinned revision.
- The upstream target is compiled as C++17 while the maintained Driver4VR core is C++20. This is an intentional compatibility boundary today, not evidence that the upstream project itself is C++20.
- `ONLYKINECT_TRACE` changes public `SkeletonEstimator` struct layouts (including `HandMeasurement`/`HandData`), not just implementation code. Any Driver4VR translation unit that includes `SkeletonEstimator.h` must receive the same macro as the vendored library in trace builds; CMake now applies it to both the upstream target and `driver4vr_core`.

### libfreenect

- Upstream: https://github.com/OpenKinect/libfreenect
- Version pinned by the vendored CMake project: `0.7.5` (upstream tag `v0.7.5`).
- License: dual Apache-2.0 / GPL-2.0; upstream licensing files and notices are retained under `third_party/libfreenect/`.
- Compared the eight C source files compiled by Driver4VR CMake (`core.c`, `tilt.c`, `cameras.c`, `flags.c`, `usb_libusb10.c`, `registration.c`, `audio.c`, `loader.c`) and the three public headers (`libfreenect.h`, `libfreenect_registration.h`, `libfreenect_audio.h`) against upstream tag `v0.7.5`. All eleven compared files were byte-for-byte identical during the 2026-12-21 audit. The audio header was not part of this comparison.
- Driver4VR compiles only the required native C library sources for its Linux Kinect v1 Depth capture. The vendored examples, language wrappers, OpenNI2 driver, and other platform assets are not linked into the maintained runtime.
- **Redistribution item still open:** the vendored `CONTRIB` file says it is not valid for non-git distributions and that a complete contributor list must be generated from the source Git revision (or a valid release snapshot used). The current file is a generic notice, not a generated contributor list. Before distributing source archives or binaries containing this vendored library, resolve this requirement and confirm which license option is being used. Do not treat the presence of `APACHE20`, `GPL2`, and `CONTRIB` alone as proof that every redistribution format is compliant.

## Project-owned integration and behavior

The following are Driver4VR integration layers rather than verbatim upstream files:

- `cpp-engine/src/onlykinect_skeleton_adapter.cpp` and its public header: conversion from Driver4VR DepthFrame/intrinsics to OnlyKinect input, invocation and conversion of estimator output into Driver4VR tracking contracts.
- `cpp-engine/src/depth_tracking_pipeline.cpp`: orchestration of Depth geometry, OnlyKinect skeleton output, semantic head/hand arbitration, and temporal tracking.
- `cpp-engine/src/depth_anchor_detector.cpp`, `depth_processing.cpp`, and related headers: Driver4VR geometry-first proposal and scene processing implementation.

These files still require line-by-line provenance review against the cited references and repository history before every section can be classified as wholly original. A reference link in `REFERENCES.md` does not prove whether a particular implementation is original, adapted, or copied.

## Required audit procedure for every future change

1. Identify the source of the algorithm/code: project history, upstream repository, documentation, paper, or example.
2. Record exact upstream URL, revision/version, file paths, and license when code is copied or adapted.
3. Compare the upstream implementation with the local version; distinguish unchanged vendor files, explicit patches, and independent reimplementations.
4. Check sensor generation and mode (Kinect v1 Depth-first), coordinate system, units, timestamps, USB behavior, dependencies, and C++ compatibility.
5. Check correctness and failure behavior: invalid frames, occlusion, multiple people, identity swaps, missing observations, and recovery.
6. Measure CPU, memory, frame age/latency, dropped frames, and USB stability before accepting performance claims. Use the target i5/GTX 1650 laptop for hardware claims; CI timings are only CI baselines.
7. Add or update regression tests, inspect the complete diff, run GCC and Clang builds/tests and relevant recording checks, then inspect GitHub Actions.
8. State exactly what was verified and what remains unverified. Compilation alone is never the acceptance criterion.

## Current audit status

- [x] Verify pinned OnlyKinect source subset and MIT notice.
- [x] Verify the C sources currently compiled from libfreenect against upstream v0.7.5.
- [ ] Resolve libfreenect `CONTRIB` requirements for non-git source distributions and record the selected license path.
- [ ] Audit the remaining native implementation and archived examples file-by-file for copied/adapted code and license obligations.
- [ ] Verify runtime behavior and performance on the target Kinect v1 / USB controller / laptop; CI and archived recordings do not replace this.
