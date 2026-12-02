# Assignment 7 — Screen Recording Checklist

## Before recording

- [ ] Stereo calibration file loads successfully in the app.
- [ ] Sidebar shows the expected image size and baseline.
- [ ] Left/right camera order is correct.
- [ ] App runs without Python errors.
- [ ] Object image pair and room videos are the actual experimental captures.
- [ ] Physical reference measurements are written down.

## Problem 1 demonstration

- [ ] Show both uploaded stereo images.
- [ ] Show the rectified left image and disparity preview.
- [ ] Select the object boundary vertices in order.
- [ ] Run dimension estimation.
- [ ] Show the 3-D coordinates, estimated edge dimensions, and comparison with physical measurements.

## Problem 3 demonstration — ETH3D sequence

- [ ] Open the ETH3D sequence tab and show the 263 synchronized timestamp pairs.
- [ ] Show the selected frame and its timestamp.
- [ ] Show rectified left/right images and the disparity/depth previews.
- [ ] Explain that camera 2 (`rgb2`) is used as left and camera 1 (`rgb`) as right.
- [ ] Explain that the stereo baseline unit is not explicitly labelled in the ETH3D SLAM format page; do not call dimensions metres without a verified conversion.
- [ ] Only select F1–F4 and C1–C4 if all eight room corners are visible and have reliable disparity in the same frame.
- [ ] State that this is a cluttered laboratory scene and no independent room dimensions are provided.

## Problem 3 demonstration — own residential-room stereo videos (if required)

- [ ] Upload both synchronized room videos.
- [ ] Show the selected frame index and any synchronization offset.
- [ ] Show the rectified frame and disparity preview.
- [ ] Select F1–F4 and C1–C4 in the required order.
- [ ] Show estimated width, length, height, and optional volume.
- [ ] Compare against tape-measure references.

## Closing

- [ ] Briefly mention limitations (texture, occlusion, sync, corner visibility, rectangular-room assumption).
- [ ] Show the GitHub repository and README instructions.
- [ ] Keep the recording focused on a real working run; do not present synthetic unit-test values as experimental measurements.
