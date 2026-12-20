# Public depth datasets for CompactDepthRefiner

This file records the supported public-data sources and the import boundary. The raw archives are intentionally **not** stored in Git: NYU is about 92 GB, and BIWI has non-commercial-use terms.

## Supported sources

### NYU Hand Pose Dataset v2

- Official page: https://jonathantompson.github.io/NYU_Hand_Pose_Dataset.htm
- Archive: `nyu_hand_dataset_v2.zip` (about 92 GB).
- 72,757 train and 8,252 test RGB-D frames; annotations contain 36 hand landmarks in UVD and XYZ.
- The authors state CC BY 4.0. Preserve attribution and the paper citation when redistributing derived annotations.
- The archive contains three Kinect views. Start with camera 1 (frontal) and real `depth_1_*.png`; do not mix synthetic depth into the real-depth training split.
- Depth is packed into PNG green/blue channels: `depth_mm = (G << 8) | B`. Do not read these PNGs as ordinary grayscale.

Citation:
Jonathan Tompson, Murphy Stein, Yann LeCun, Ken Perlin. “Real-Time Continuous Pose Recovery of Human Hands Using Convolutional Networks.” ACM Transactions on Graphics 33 (2014).

### BIWI Kinect Head Pose Database

- Dataset card / metadata: https://huggingface.co/datasets/ETHZurich/biwi_kinect_head_pose
- Original archive: https://data.vision.ee.ethz.ch/cvl/gfanelli/kinect_head_pose_db.tgz
- About 15K 640x480 depth frames from 20 people, with 3D head position and rotation.
- Terms: non-commercial use such as university research and education. Do not redistribute the archive or derived data without checking the provider's current terms.
- Keep subjects separated between train/validation/test. Convert the provider's pose matrix using an explicit, tested axis convention; do not assume its Euler angles match this project's camera convention.

Citation:
Gabriele Fanelli et al. “Random Forests for Real Time 3D Face Analysis.” International Journal of Computer Vision 101 (2013), 437–458.

## Import policy

The current `build_dataset.py` consumes this project's recording format:
- 16-bit PGM depth in millimetres;
- `camera_intrinsics.txt`;
- `landmarks.csv` with `head_center` or the project's 21 hand landmarks;
- optional `head_pose.csv`.

Public datasets must be converted to that format before training. Do not silently fabricate missing labels or treat geometry/OnlyKinect predictions as ground truth.

NYU supplies 36 named hand joints, while this project uses a 21-joint wrist-and-finger layout. The mapping must be based on the actual `joint_names` array from the archive and validated for each frame. Never map by a guessed fixed column order. Preserve the official train/test partition for reproducible comparisons, but note an important limitation: the official training set contains one subject, while the test set contains two subjects, one of whom also appears in training. Therefore the official test set is not fully subject-disjoint. Do not describe its aggregate score as cross-subject generalization. The dataset page does not provide a per-frame subject split in its format description, so do not guess which test frames belong to the unseen subject. Use a separate independently recorded person/session for a clean cross-subject evaluation. Keep every ROI augmentation from one source frame in the same split.

BIWI supplies head pose, but the current model's head ROI target is a manually labelled `head_center`. A converter must project the annotated 3D head centre with the matching camera intrinsics and convert the rotation matrix into this project's documented convention:
`R = Rz(roll) @ Ry(yaw) @ Rx(pitch)`, camera +X right, +Y down, +Z forward.
Validate the conversion on known frontal and rotated examples before training.

## Recommended training mixture

1. Train the hand branch with NYU real depth, camera 1, using only verified mappings.
2. Train the head branch with BIWI depth and verified centre/rotation conversion.
3. Fine-tune and evaluate on separately recorded Kinect v1 sessions from this project.
4. Report metrics per source and on held-out user recordings. Do not let NYU/BIWI dominate the final evaluation.
5. Keep public-source train/test identities separate; keep every ROI augmentation from one source frame in the same split.

## Current integration status

The public sources are documented, not bundled. The existing recording importer is still the only production dataset builder. A public-data converter must pass coordinate, depth-unit, joint-order, and split-leakage checks before its output is accepted by the trainer. This avoids training a model on plausible-looking but incorrectly aligned labels.
