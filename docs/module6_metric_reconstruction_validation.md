# Module 6 A4 Metric Reconstruction — Validation Notes

## Purpose

This diagnostic checks whether the existing four Module 6 photographs can support a metric multi-view reconstruction using the printed A4 sheet as a known-size planar reference. The original Module 6 images, corner annotations, and feature-matching approach are reused without changing the archived source files.

## Geometry assumption

The printed sheet is treated as A4 in landscape orientation:

- Width: 297 mm
- Height: 210 mm
- Corner order in the reference image: top-left, top-right, bottom-right, bottom-left

The earlier pose script used 210 mm for the horizontal side and 297 mm for the vertical side. That portrait coordinate convention did not match the landscape corner order used in the photographs and produced large reprojection errors. The new validation script keeps the user-confirmed A4 dimensions and uses the landscape coordinate mapping.

## Procedure

1. Load Views 1–4, the saved View 1 A4 corner coordinates, and the Module 2 single-camera calibration as an initial reference.
2. Detect SIFT features and match View 1 against each of Views 2–4.
3. Use RANSAC homographies to retain consistent feature correspondences, then restrict the correspondences to the A4 sheet.
4. Map the View 1 feature locations onto the known 297 × 210 mm A4 plane.
5. Estimate one camera intrinsic model and the four camera poses from these planar metric correspondences.
6. Perform leave-one-view-out pose validation: calibrate with two non-held-out target views and estimate the held-out view's pose.
7. Triangulate the View 1–View 2 correspondences and compare the reconstructed points against the known A4 plane.

Run from the Assignment 7 project root:

```powershell
python src\validate_module6_metric_stereo.py
```

## Results from the uploaded Module 6 data

### Calibration and pose fit

The full four-view calibration produced an RMS reprojection error of 0.755 px. Mean reprojection errors for the four fitted views were:

| View | Matched points | Mean reprojection error |
|---|---:|---:|
| 1 | 1,351 | 0.603 px |
| 2 | 1,161 | 0.578 px |
| 3 | 1,216 | 0.875 px |
| 4 | 986 | 0.521 px |

Leave-one-view-out checks gave the following mean reprojection errors on the held-out view:

| Held-out view | Calibration training views | Held-out mean reprojection error |
|---|---|---:|
| 2 | 1, 3, 4 | 1.240 px |
| 3 | 1, 2, 4 | 1.206 px |
| 4 | 1, 2, 3 | 0.903 px |

### View 1–View 2 triangulation

| Quantity | Result |
|---|---:|
| On-sheet correspondences | 1,161 |
| Estimated camera baseline | 99.29 mm |
| Median depth from View 1 camera | 345.01 mm |
| Median depth from View 2 camera | 381.35 mm |
| Mean triangulation reprojection error in View 1 | 0.200 px |
| Mean triangulation reprojection error in View 2 | 0.181 px |
| Median absolute distance from known A4 plane | 0.784 mm |
| 95th-percentile absolute distance from A4 plane | 2.357 mm |
| Median XY difference from A4 plane mapping | 0.272 mm |
| 95th-percentile XY difference from A4 plane mapping | 0.934 mm |

## Interpretation and limits

The four existing images are sufficient for a promising metric multi-view proof of concept. The image correspondences, estimated poses, triangulation, and known-plane consistency are numerically coherent under the 297 × 210 mm A4 assumption.

These results are **not yet a final object-size accuracy experiment**. The A4 dimensions and manually selected A4 boundary corners anchor the metric scale, and the camera calibration is refined using the same four-view set. The leave-one-view-out tests provide a useful check on pose reprojection, but an independent physical measurement of a separate object is still required for a final accuracy claim.

The four images are sequential views from one camera, not simultaneous images from a fixed two-camera rig. The geometry is calibrated multi-view stereo between camera positions. Before relying on this as the final interpretation of Assignment 7 Problem 1, confirm that the instructor accepts sequential calibrated views as the stereo setup. Otherwise, the two-phone fixed stereo capture remains the safer literal interpretation.

## Reproducible outputs

The script writes:

- `outputs/module6_validation/a4_metric_stereo_validation.json`
- `outputs/module6_validation/a4_refined_calibration.npz`
- `outputs/module6_validation/metric_camera_poses.json`
- `outputs/module6_validation/view1_view2_triangulated_points.csv`

The original Module 2 and Module 6 reference files remain unchanged.
