# C++ architecture references

These projects inform the maintained native implementation. They are references, not all mandatory runtime dependencies. The current detector has already adopted selected geometry-first ideas from OnlyKinect; references do not imply that the complete upstream implementations were imported.

## Capture and classical computer vision

- [OpenKinect / libfreenect](https://github.com/OpenKinect/libfreenect) — Kinect v1 USB capture, depth modes, timestamps and factory calibration. The repository's vendored source is reused.
- [OpenCV](https://opencv.org/) — live Depth viewer, image visualization and optional classic CV helpers.
- [Eigen](https://eigen.tuxfamily.org/) — candidate library for 3D transforms, rotations and linear algebra when project-owned math is no longer sufficient.
- [Point Cloud Library](https://pointclouds.org/) and [Open3D](https://www.open3d.org/) — offline point-cloud experiments only; avoid adding either to the minimum runtime without measured need.

## Geometry and tracking references

- [OnlyKinect](https://github.com/Adixqa/OnlyKinect) — MIT-licensed C++ reference for Kinect v1/v2. Selected ideas implemented in our detector: sampled depth back-projection to 3D, RANSAC floor and plausible wall-plane estimation, room-plane filtering, depth-adaptive 3D clustering, physical component dimensions and head vertical-profile analysis (head cap / neck / shoulder transition). Its hand-state measurement relies on wrist/forearm direction after skeleton estimation; it is not a standalone full-frame hand detector. We do not import its full skeleton solver or persistent CUDA clustering path. Preserve the MIT notice if copying source code rather than reimplementing ideas.
- [Skeltrack C++](https://github.com/mdgomes/skeltrack) — historical depth-only skeleton algorithm. Possible ideas for later evaluation: select a foreground component around a calibrated/focus point, build a reduced 3D depth graph and use geodesic distances with torso/shoulder geometry. The repository dates to 2013 and warns that optimization is not guaranteed. It is not a runtime dependency.
- [HandTracker_KinectV1](https://github.com/jonasfehr/HandTracker_KinectV1) — historical Kinect v1 palm/contour and depth-geometry ideas. Port algorithms selectively rather than importing its legacy framework stack.
- [clovistessier/kinect-hand-tracker-osc](https://github.com/clovistessier/kinect-hand-tracker-osc) — historical depth blob segmentation and temporal region-association reference from the archived Python prototype; not a dependency of the native engine.

## Temporal tracking and model inference

- [One Euro Filter](https://gery.casiez.net/1euro/) — implemented baseline for smoothing measured 3D positions with speed-adaptive response.
- Kalman filtering — candidate for motion prediction and data association; evaluate against One Euro on recorded sequences before adding complexity.
- [ONNX Runtime](https://onnxruntime.ai/) — optional C++ inference for portable ONNX models; CPU remains the required baseline, CUDA is optional.
- [NVIDIA A2J Hand Pose Estimation](https://github.com/NVIDIA-AI-IOT/a2j_handpose_3d) — candidate hand/finger joint refiner for cropped Depth ROIs. It is not a full-frame two-hand detector; verify the current model format, operators and licence before integration.

## Dataset references

Datasets researched during the archived Python prototype are listed in [legacy/DATASETS.md](legacy/DATASETS.md). BIWI may inform head position/orientation; NYU/MSRA/ICVL-style datasets may inform hand pose. Verify data terms and camera/calibration differences before training or redistribution. Synthetic-only metrics are never accepted as real Kinect accuracy.
\n## Upper-body skeletal tracking\n\n- [OnlyKinect](https://github.com/Adixqa/OnlyKinect) — MIT-licensed cross-platform Kinect v1/v2 tracking. Driver4VR vendors only its depth-based `HumanoidDetector`, `SkeletonEstimator`, related headers and original MIT license at commit `e93796bc266ad668b907632aa0740106f5613ed2`.\n