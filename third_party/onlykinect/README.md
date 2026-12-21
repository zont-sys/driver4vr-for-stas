# OnlyKinect skeleton estimator (vendored subset)

This directory contains a minimal source subset of [Adixqa/OnlyKinect](https://github.com/Adixqa/OnlyKinect), pinned to upstream commit:

`e93796bc266ad668b907632aa0740106f5613ed2` (2026-12-11).

Imported source files:
- `HumanoidDetector.cpp` — depth clustering, floor/wall removal, person segmentation and body-part labels.
- `SkeletonEstimator.cpp` — 3D torso fitting, limb fitting, anatomical side continuity, temporal filtering and bone-length projection.
- `Humanoid.cpp` — anthropometric constraints used by the estimator.
- Required public headers, the upstream trace header, and `TraceSettings.inc` (used only when optional trace diagnostics are compiled).

The capture backends, C API, GUI, recording system, CUDA implementation and platform installers are intentionally not included. Driver4VR feeds its existing Kinect-v1 depth frames and camera intrinsics to the detector directly. The imported estimator is built CPU-only; CUDA/Metal are disabled.

The upstream project is distributed under the MIT License. Its original license is retained in [LICENSE](LICENSE). Do not remove the copyright notice when modifying this subset.
