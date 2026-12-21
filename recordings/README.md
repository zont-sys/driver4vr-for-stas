# Kinect recordings and person-presence labels

This directory stores real Kinect v1 Depth sessions used for offline regression and detector validation. A recording folder contains 16-bit PGM frames, camera intrinsics and frame metadata.


## Frame metadata and clocks

New recordings use this metadata header:

```csv
filename,frame_index,sensor_timestamp_ticks,arrival_monotonic_ns
```

`sensor_timestamp_ticks` is the raw 32-bit Kinect v1 device-clock counter at 60 MHz. It is **not milliseconds** and wraps approximately every 71.6 seconds. Do not calculate elapsed time by subtracting raw values without handling wraparound.

`arrival_monotonic_ns` is the host's monotonic timestamp captured when the frame callback receives the image. The live tracking pipeline uses this host clock for frame-to-frame timing. It is independent of wall-clock time and must not be compared with timestamps from another machine.

Older recordings may have the legacy column name `sensor_timestamp_ms`; those values were also raw device ticks. The C++ reader accepts both headers and interprets both as raw ticks.

## Current recording

`kinect-1797746161537/` contains 732 frames at 640×480, the factory depth-camera intrinsics and `recording.csv`. Its `person_presence.csv` labels three positive example frames:

| Frame | Expected person | Observed selected-component dimensions (W × H × D) |
| --- | --- | ---: |
| `depth_000001.pgm` | yes | 479 × 1362 × 211 mm |
| `depth_000366.pgm` | yes | 524 × 1506 × 442 mm |
| `depth_000732.pgm` | yes | 633 × 1364 × 256 mm |

The dimension ranges in the CSV are intentionally broad sanity bounds, not precise anthropometric ground truth. These labels verify that an expected person is selected and that its 3D extent is plausible.

## Label format

Place `person_presence.csv` beside `recording.csv`. It must contain these columns:

| Column | Meaning |
| --- | --- |
| `filename` | Plain PGM filename, e.g. `depth_000366.pgm` |
| `expected_person` | `true` if a person is visible; `false` for a labelled negative frame |
| `min_width_mm`, `max_width_mm` | Allowed selected-component width for positive samples |
| `min_height_mm`, `max_height_mm` | Allowed selected-component height for positive samples |
| `min_depth_mm`, `max_depth_mm` | Allowed selected-component depth extent for positive samples |

One row is one manually chosen frame. Positive rows require all six finite, positive dimension bounds, with each minimum smaller than its maximum. Negative rows may leave the bounds empty. Filenames must be unique and refer to existing PGM frames.

Example:

```csv
filename,expected_person,min_width_mm,max_width_mm,min_height_mm,max_height_mm,min_depth_mm,max_depth_mm
depth_000366.pgm,true,350,900,1000,1900,100,1000
depth_000500.pgm,false,,,,,
```

The example negative row is illustrative: only add it when manual inspection confirms that no person is visible in that frame. Do not label a missed detection as a negative example; that would hide a false negative.

## Visual review and detailed reports without the sensor

The recordings can be reviewed on a PC without a connected Kinect. Build the offline-only GUI from the repository root:

    CC=clang CXX=clang++ cmake -S cpp-engine -B build/cpp-recording-viewer \
      -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DDRIVER4VR_BUILD_KINECT_VIEWER=OFF \
      -DDRIVER4VR_BUILD_RECORDING_VIEWER=ON
    cmake --build build/cpp-recording-viewer --target driver4vr_recording_viewer -j"$(nproc)"
    ./build/cpp-recording-viewer/driver4vr_recording_viewer recordings/kinect-1797746161537

The viewer draws the selected-person bounding box, head position and up to two unordered hand proposals. Use SPACE to pause, N to step, R to restart, +/- for speed and O to toggle overlays.

Press E to replay the entire session and export:
- frame-report.csv — one row per input frame, including person detection, image-space bounds, 3D dimensions, head state and head-profile diagnostics, and up to two hand proposals with pixel/3D coordinates and confidence;
- summary.md — aggregate coverage, head state, two-hand proposal and 3D-profile counts, plus the names of frames where no person component was selected.

The report defaults to recording-reports/<recording-name>/. It is generated from a fresh full replay, not just the frames viewed since opening the window.

## Manual head and hand landmarks

Press **A** in the offline GUI to pause playback and enter annotation mode. Click the selected point directly on the native-resolution Depth image. Labels are auto-saved to:

```
recordings/<recording-name>/landmarks.csv
```

Controls: **H** selects the head center; **L** selects the anatomical left hand; **T** selects the anatomical right hand; **TAB** switches sides; **0–9** selects the corresponding hand-point index; **[ / ]** moves through indices 0–20; **I** marks the selected point occluded; **C** clears the selected point; **S** saves explicitly; **A** exits annotation mode.

The hand layout uses 21 points: wrist at index 0, thumb at 1–4, index at 5–8, middle at 9–12, ring at 13–16 and pinky at 17–20. Label the visible anatomical landmarks, not the current H1/H2 proposal numbers. The viewer stores pixel coordinates, a local median depth sample when available, and camera-space XYZ computed from this recording's intrinsics. Invalid depth does not discard the 2D label. An `occluded` point is explicitly different from an unlabelled point.

The CSV is a long-form annotation file with one row per labelled landmark and frame. It contains no automatic pseudo-labels. Existing labels are loaded on startup and are preserved when adding points to other frames. Only inspected frames should be labelled; do not mark a detector miss as a negative human example. The root `.gitignore` allows `landmarks.csv` and `person_presence.csv` to be committed while keeping raw recording payloads ignored. The annotation CSV is deliberately stored as a separate sidecar; do not rebuild or replace the 40 MB recording ZIP just to publish labels.

After annotating, publish only the label file:

```sh
git status --short -- recordings/<recording-name>/landmarks.csv
git add recordings/<recording-name>/landmarks.csv
git commit -m "data: add Kinect landmark annotations"
git push
```

If Git still reports the file as ignored, inspect the matching rule before staging it:

```sh
git check-ignore -v recordings/<recording-name>/landmarks.csv
```

The archive audit checks the expanded recording's `landmarks.csv` first and only falls back to a CSV embedded in the ZIP. A missing sidecar is reported as a dataset-readiness failure; it does not mean the local annotation file is incorrect.

Validate the file before using it for training:

```sh
python3 tools/validate_landmark_annotations.py recordings/kinect-1797746161537
```

The validator checks frame references, bounds, duplicate labels, visibility states and 3D fields; it also reports how many frames have complete 21-point hands. Add `--require-complete-hands` once the selected frames have both hands fully annotated. CI runs this validator for every committed `landmarks.csv`.

For headless export, without opening OpenCV GUI:

    ./build/cpp-recording-viewer/driver4vr_recording_viewer \
      --export-report-only recordings/kinect-1797746161537 \
      --report-dir build/kinect-cpp-report

## Automated verification

From the repository root:

```sh
python3 tools/verify_person_recordings.py \
  --inspector build/cpp-engine-clang/driver4vr_depth_sequence_inspect \
  --recordings recordings \
  --reports build/kinect-recording-reports \
  --min-body-detection-ratio 0.95
```

The tool discovers every directory under `recordings/` that contains `recording.csv`, replays the full sequence with the native C++ inspector, and then:

- verifies every labelled positive frame has `body=yes`;
- verifies every labelled negative frame has `body=no`;
- checks physical width, height and depth against positive-frame bounds;
- checks overall person-selection coverage across the entire recording (95% by default);
- saves the full per-frame sequence output, stderr (when present) and a Markdown summary in the reports directory.

The global coverage threshold does not replace labelled-frame checks. A recording should include positive labels across different body positions and poses. Add confirmed negative labels when available to catch false positives. Do not claim head/hand accuracy from person-presence labels.

The GitHub Actions Clang job runs this validator after CTest and uploads the reports as the `kinect-recording-reports` artifact (7-day retention). GCC also builds and runs the native unit tests; the long real-recording replay is performed once in the Clang job.
