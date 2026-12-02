# Assignment 7 — Reuse of Previous Coursework

## Module 2: main foundation for Problem 1

The saved Module 2 report documents smartphone camera calibration with a 5 × 8 inner-corner checkerboard, 30 mm squares, a 0.6274 px mean reprojection error, and a measured 2-D planar object workflow. Its projection equations are \(X=(u-c_x)Z/f_x\), \(Y=(v-c_y)Z/f_y\), followed by Euclidean distance between reconstructed endpoints. Its implemented measurement approach also uses a planar homography and a known metric target grid.

The Module 2 `.npz` uploaded for this assignment contains only a single camera's `camera_matrix`, `dist_coeffs`, `image_size`, and calibration errors. It does **not** contain a stereo rotation/translation, rectification matrices, or `Q`. Thus it is useful as a reference and confirms the camera-model parameters, but it is not itself a stereo calibration.

The new Assignment 7 implementation adds a paired checkerboard calibration, stereo rectification, disparity, 3-D triangulation, and object-edge distance calculations. The Module 2 files have been copied into `references/module2/` and left unchanged.

## Module 6: metric multi-view proof of concept and supporting foundation for Problem 3

Module 6 provides a useful image-correspondence pipeline: SIFT features, feature matching, RANSAC homographies, camera-pose reasoning, and 3-D visualizations. These are relevant to matching room features across views and understanding camera motion.

The uploaded `relative_sfm_results.json` explicitly labels the translations and camera positions as relative SfM units with arbitrary scale. Those values cannot directly be used as room dimensions.

The uploaded `1sfm_pose_reconstruction.py` originally used 210 mm for the horizontal A4 side and 297 mm for the vertical side. The user confirmed the photographed sheet is A4; the visible corner order is landscape, so the corrected planar coordinate convention is 297 × 210 mm. The original script and reference files are retained unchanged.

A separate Assignment 7 diagnostic, `src/validate_module6_metric_stereo.py`, uses the A4 sheet as a known metric plane, estimates a refined camera model from SIFT/RANSAC correspondences across the four views, tests held-out views, and triangulates points between Views 1 and 2. The current run gives a 0.755 px calibration RMS, held-out mean reprojection errors of 0.90–1.24 px, a 99.29 mm View 1–View 2 baseline, and mean triangulation reprojection errors below 0.21 px in both views. See `docs/module6_metric_reconstruction_validation.md` for the full results and caveats.

This is sequential calibrated multi-view geometry using one camera moved between positions, not a simultaneous fixed stereo rig. It is a promising route for reusing the existing data, but the instructor should confirm that sequential views satisfy the intended meaning of calibrated stereo in Problem 1. An independent physical measurement of a separate object is still required before reporting object-size accuracy.

## Original files retained

- `references/module2/`: original Module 2 geometry and measurement code, its saved camera calibration, and theory.
- `references/module6/`: selected original SFM scripts, images, result JSON files, and corner definitions.

No source files from the original coursework were overwritten.
