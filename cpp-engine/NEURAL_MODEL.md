# Compact neural refinement for head and hands

Статус: **design decision; implementation and training are not complete**.

## Why the archived network is rejected

Do not port `legacy/models/neural_depth_pose_v1.*` into the native runtime.

Its archived test metrics are measured on procedurally generated depth frames only:

| Output | Mean error | P90 error | False positive rate |
|---|---:|---:|---:|
| Head position | 10.68 cm | 21.48 cm | 15.43% |
| Left hand anchor | 11.36 cm | 21.32 cm | 31.54% |
| Right hand anchor | 13.84 cm | 24.54 cm | 29.53% |

Mean head-orientation error is 50.27°. The model has 124,155 parameters, but its size does not compensate for poor localization. These numbers do not establish real-Kinect performance.

The old `.pt`, `.npz`, preprocessing and decoder must not become the new runtime model or a quality baseline.

## Runtime architecture

The mandatory C++ geometry pipeline remains responsible for full-frame discovery, while the vendored CPU-only OnlyKinect estimator supplies depth-supported upper-body joints:

1. Find the person component and estimate its bounds.
2. Propose a head ROI and up to two unordered hand ROIs.
3. Run OnlyKinect body segmentation and its 3D torso/limb fitting to estimate spine, neck, shoulders, elbows, wrists and palms.
4. Reject invalid depth and impossible 3D geometry.
5. Send only valid head and hand crops to the optional neural refiner.
6. Fuse neural corrections only when their per-task and per-joint confidence is high enough; otherwise preserve geometry/OnlyKinect output.
7. Keep source and state (observed, inferred, predicted, lost) distinct in the public tracking data and reports.

The network must not replace full-frame geometry, invent a person when no person candidate exists, or assign anatomical LEFT/RIGHT per frame.

## Model design

Build one compact depth-only multi-task model with a shared lightweight encoder and task-specific output heads. Use depthwise-separable / inverted-residual blocks rather than copying A2J's ResNet-50 backbone.

Process the head crop and both hand crops as a small ROI batch in one inference call. Each crop is normalized around its geometric proposal and contains:
- depth offset relative to the proposal depth;
- a valid-depth mask;
- an optional proposal-prior channel, with a fixed documented normalization.

Target output heads:

### Head ROI
- 2D center correction and local depth residual, converted to camera-space XYZ with the recorded intrinsics;
- continuous 6D rotation representation;
- independent position, rotation and visibility confidence.

Rotation remains optional. Low-confidence or ambiguous orientation must be reported as unavailable, not converted into a confident yaw/pitch/roll.

### Hand ROI
- 21 hand landmarks (wrist, palm and finger joints), expressed relative to the palm/root in metric camera space;
- per-joint visibility/confidence;
- a palm/root correction compatible with the geometric 3D candidate.

The hand model refines a crop already proposed by geometry. It is not a full-frame hand detector. Anatomical LEFT/RIGHT comes only from the existing calibration and temporal association module.

## Data and training

- Head supervision: BIWI Kinect depth + 3D head pose.
- Hand supervision: NYU, MSRA and/or ICVL depth + 3D hand joints, after checking format, license and camera conventions.
- Local recordings: use the offline GUI to annotate the head center and all 21 landmarks on each visible hand for selected real frames. These labels can validate the geometric detector and provide real-Kinect domain examples; use public labelled datasets for the broader pose coverage needed to train all joints robustly.
- Use subject/session-separated train, validation and test splits. Never split adjacent frames from one recording randomly across train and test.
- Apply Kinect-specific depth augmentation: quantization/noise, missing-depth holes, edge artifacts, ROI scale/translation, partial occlusion and distance variation.
- Use masked multi-task losses so a head-only dataset does not fabricate hand labels and a hand-only dataset does not fabricate head labels.
- Keep synthetic data as augmentation only. It must not be the sole validation set.

## Inference and performance

- Export a fixed-shape ONNX model and run it from C++ using ONNX Runtime.
- CPU execution is the default and must work without CUDA.
- CUDA execution is optional and must be explicitly enabled; no persistent GPU context/model is created in idle mode.
- Batch the available ROIs to avoid three independent model dispatches per frame.
- Report model load time, inference p50/p95, CPU time, optional GPU memory, and end-to-end frame age separately.
- If model load or inference fails, continue with the geometric detector and expose the fallback state in the viewer/report.

## Acceptance criteria

A trained artifact is not accepted merely because training loss decreases or synthetic accuracy is high.

On held-out real Kinect-labelled frames, compare geometry-only and geometry-plus-network using:
- head 3D median and P90 position error;
- palm/root 3D median and P90 position error;
- 21-joint mean/P90 error when full hand labels exist;
- false-positive and missed-detection rates;
- head orientation angular error, reported separately;
- inference latency p50/p95 and memory use.

The neural path is enabled by default only after it improves real-data localization over the geometric baseline without unacceptable false positives or latency. Until then, it remains opt-in and geometry stays authoritative.

## Current baseline: OnlyKinect

The current native baseline vendors the MIT-licensed depth-only `HumanoidDetector` and `SkeletonEstimator` from OnlyKinect commit `e93796bc266ad668b907632aa0740106f5613ed2`. It is built CPU-only and receives Driver4VR's existing PGM/live Kinect v1 depth frames and intrinsics. No ONNX model is included yet. Its joint outputs are the non-neural baseline against which the compact refiner must be measured.

## References

- A2J paper: https://arxiv.org/abs/1908.09999
- A2J implementation: https://github.com/NVIDIA-AI-IOT/a2j_handpose_3d
- NYU Hand Pose Dataset: https://jonathantompson.github.io/NYU_Hand_Pose_Dataset.htm

A2J's anchor aggregation is a useful hand-pose idea, but its published ResNet-50 backbone and benchmark hardware are not copied as the target runtime architecture.
