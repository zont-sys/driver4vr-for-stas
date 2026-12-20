# C++ architecture references

These projects inform the maintained native implementation. They are references, not all mandatory runtime dependencies.

## Capture and classical computer vision

- [OpenKinect / libfreenect](https://github.com/OpenKinect/libfreenect) — Kinect v1 USB capture, depth modes, timestamps and factory calibration. The repository's vendored source is reused.
- [OpenCV](https://opencv.org/) — Depth image preprocessing, morphology, contours, visualization and optional classic CV helpers.
- [Eigen](https://eigen.tuxfamily.org/) — Candidate library for 3D transforms, rotations and linear algebra when project-owned math is no longer sufficient.
- [Point Cloud Library](https://pointclouds.org/) and [Open3D](https://www.open3d.org/) — Offline point-cloud experiments only; avoid adding either to the minimum runtime without measured need.

## Temporal tracking and model inference

- [ONNX Runtime](https://onnxruntime.ai/) — Optional C++ inference for portable ONNX models; CPU remains the required baseline, CUDA is optional.
- [NVIDIA A2J Hand Pose Estimation](https://github.com/NVIDIA-AI-IOT/a2j_handpose_3d) — Candidate hand/finger joint refiner for cropped Depth ROIs. It is not a full-frame two-hand detector; verify the current model format, operators and licence before integration.
- [HandTracker_KinectV1](https://github.com/jonasfehr/HandTracker_KinectV1) — Historical Kinect v1 palm/contour and depth-geometry ideas; port algorithms selectively rather than importing its legacy framework stack.
- [OnlyKinect](https://github.com/Adixqa/OnlyKinect) — active MIT-licensed C++ reference for Kinect v1/v2. Particularly useful for the next detector redesign: back-project sampled depth pixels to 3D, estimate/remove floor and wall planes, cluster with a depth-adaptive 3D distance threshold, classify blobs by physical human dimensions/fill, and detect the head from its vertical width profile above the neck/shoulder transition. Its hand-state measurement is downstream of an estimated wrist/forearm direction; it is not a standalone full-frame hand detector. The full skeleton estimator is much larger than our head + two hands target, so port only measured, isolated geometry ideas. Keep our C++20/CPU-first runtime; leave its optional persistent CUDA clustering path disabled for the GTX 1650 memory constraint. If copying source code rather than reimplementing ideas, retain the MIT copyright and licence notice.
- [Skeltrack C++](https://github.com/mdgomes/skeltrack) — Historical depth-only skeleton algorithm. Useful ideas: select a foreground component around a calibrated/focus point instead of blindly taking the largest blob; build a reduced 3D depth graph; use geodesic/Dijkstra distances and torso/shoulder geometry to propose head and hand extrema. The repository dates to 2013 and explicitly says the C++ port is not guaranteed to be optimized. Treat it as an algorithm reference, not a runtime dependency; retain our explicit anatomical hand calibration and temporal 3D identity tracker.

## Dataset references

Datasets researched during the Python prototype are archived in [legacy/DATASETS.md](legacy/DATASETS.md). BIWI can inform head position/orientation; NYU/MSRA/ICVL-style datasets can inform hand pose. Verify data terms and camera/calibration differences before training or redistribution. Synthetic-only metrics are never accepted as real Kinect accuracy.
