# Assignment 7 — Problem 1 Preliminary Object Measurement

## Object and source images

A rectangular printed feature was selected from the Module 6 menu photographs: the grey-and-maroon **Grand Eats banner panel**. The adjacent food photograph is excluded from the selected rectangle.

The source views are `references/module6/view1.jpeg` and `references/module6/view2.jpeg`. They are two sequential photographs taken with the same camera while the menu remained stationary.

## Metric reference and camera geometry

The A4 sheet is treated as a known planar metric reference, with dimensions 297 mm × 210 mm in the landscape orientation confirmed for this capture. The four manually selected A4 boundary corners provide the mapping between pixels in View 1 and metric coordinates on the page.

The refined camera matrix, distortion parameters and two camera poses are loaded from `outputs/module6_validation/metric_camera_poses.json`. The two projection matrices are

\[
P_1=K[R_1\mid t_1],\qquad P_2=K[R_2\mid t_2].
\]

SIFT feature matches and RANSAC estimate a planar homography from View 1 to View 2. This homography transfers the four manually selected banner corners from View 1 into corresponding image locations in View 2. After lens-distortion correction, OpenCV triangulates the corresponding corner rays using \(P_1\) and \(P_2\).

For a triangulated 3D corner \(X\), camera-coordinate depth is taken from the third component of

\[
X_{c1}=R_1X+t_1,\qquad X_{c2}=R_2X+t_2.
\]

The four edge lengths are computed with the Euclidean distance formula

\[
L_i=\lVert X_{i+1}-X_i\rVert_2,
\]

with the final corner joined back to the first. The reported rectangle width and height are the averages of their opposite edges.

## Preliminary results

| Quantity | Result |
|---|---:|
| Good SIFT matches | 1,325 |
| RANSAC homography inliers | 1,161 |
| Inliers retained on A4 sheet | 1,161 |
| View 1 mean corner reprojection error | 0.462 px |
| View 2 mean corner reprojection error | 0.400 px |
| Estimated width (average opposite edges) | 199.60 mm (19.96 cm) |
| Estimated height (average opposite edges) | 64.24 mm (6.42 cm) |

Individual triangulated edge lengths, in top/right/bottom/left order, are 201.27 mm, 65.88 mm, 197.93 mm and 62.59 mm.

Estimated camera-coordinate depths of the four corners are:

| Corner | View 1 Z (mm) | View 2 Z (mm) |
|---|---:|---:|
| Top-left | 334.06 | 385.65 |
| Top-right | 343.40 | 388.93 |
| Bottom-right | 337.16 | 401.67 |
| Bottom-left | 328.55 | 398.08 |

## Interpretation and limitations

The preliminary result estimates the selected printed banner panel at approximately **20.0 cm × 6.4 cm**. Reprojection errors are small for the four selected corners, and the triangulated points lie close to the known A4 plane in the broader geometry validation.

This result is not yet an independent measurement-accuracy validation. The four banner corners were manually selected in View 1, their View 2 correspondences were transferred with a planar homography, and the metric scale comes from the assumed A4 dimensions and manually selected page corners. The planar-coordinate cross-check uses the same A4 reference and is therefore a consistency check, not independent ground truth.

**Important stereo qualification:** View 1 and View 2 are sequential images from one moving camera, not simultaneous left/right images from a fixed two-camera rig. The procedure is calibrated sequential multi-view triangulation. It demonstrates the relevant calibrated geometry and depth/size calculations, but should not be represented as a fixed stereo-rig experiment. Instructor approval is needed before using this as the final interpretation of “calibrated stereo” in Problem 1. If a simultaneous stereo setup is required, capture synchronized images with the two available iPhones and perform a true stereo calibration.

## Reproduction

From the project root:

```bash
python src/validate_module6_metric_stereo.py
python src/measure_module6_object.py
```

Outputs are written under `outputs/module6_validation/`:

- `menu_panel_metric_measurement.json`
- `menu_panel_3d_corners.csv`
- `menu_panel_view1_annotated.jpg`
- `menu_panel_view2_annotated.jpg`

The code is a preliminary demonstrator. Confirm that the green outline selects the intended banner area before using the dimensions in a final report.
