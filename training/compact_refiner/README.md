# CompactDepthRefiner training scaffold

This directory defines the small depth-only network intended to refine the
geometric/OnlyKinect head and hand proposals. It is intentionally not wired
into tracking yet and has no trained checkpoint.

## Architecture

CompactDepthRefiner uses a shared depthwise-separable encoder and four task
heads. At 128x128 ROI resolution it accepts a batch of head and hand crops in
one forward pass.

Input tensor: [N, 4, 128, 128] float32:

1. depth offset from the geometric proposal, normalized by 1000 mm;
2. valid-depth mask;
3. Gaussian proposal-prior map;
4. task plane (0 for head, 1 for hand).

Outputs: proposal-root correction; optional head rotation in continuous 6D
form; head position/orientation confidence logits; and 21 hand landmarks with
3D offsets and visibility logits.

## Export

After training a checkpoint:

    python export_onnx.py --checkpoint checkpoints/best.pt \
      --output ../../models/compact_depth_refiner.onnx

The C++ runtime integration is a separate step. It must remain optional, use
CPU fallback, batch available ROIs, and expose an explicit disabled/fallback
state when the ONNX file or runtime provider is unavailable.

## Important

- Do not use the archived synthetic-only network or its weights.
- Do not enable randomly initialized or untrained weights in live tracking.
- Head rotation requires real 3D head-pose supervision; local head-center clicks
  alone are not orientation labels.
- Hand supervision must keep visibility masks and camera-space conventions.
- Split validation/test by recording session or subject, never by adjacent frame.
