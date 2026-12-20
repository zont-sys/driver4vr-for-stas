# Kinect recordings

Each recording directory contains the raw 16-bit depth frames, camera intrinsics,
capture metadata, and a `person_presence.csv` file with manually selected
positive/negative person-presence examples.

The C++ CI job replays every directory containing `recording.csv` and checks:

- every annotated positive frame contains a detected person;
- detected 3D width, height, and depth stay inside the frame-specific human-size
  ranges in `person_presence.csv`;
- overall person-detection coverage reaches at least 95% of frames.

To annotate another recording, add a `person_presence.csv` beside its
`recording.csv`. Use one row per labelled frame. For positive labels, provide
plausible minimum and maximum dimensions in millimetres. Negative labels use
`false` and may leave the dimension columns empty.

Head proposals, two-hand candidate coverage, and 3D head-profile coverage are
also included in the CI report for diagnostics, but are not part of this
person-presence pass/fail check.
