#!/usr/bin/env python3
"""Validate metric reconstruction from the existing Module 6 four-view set.

This diagnostic reuses the four photographs of the same A4 sheet from Module 6.
The sheet is treated as a known planar metric reference (297 x 210 mm, landscape).
SIFT/RANSAC provides corresponding points between View 1 and Views 2-4. The known
A4 boundary in View 1 maps those feature points into metric plane coordinates.
OpenCV then estimates a common camera calibration and each view's pose. Finally,
Views 1 and 2 are treated as a calibrated two-view pair and triangulated.

Important limitation:
- These are sequential views from one camera, not simultaneous exposures from a
  rigid two-camera rig. The experiment is calibrated multi-view geometry and may
  be used as a stereo pair only if the instructor accepts sequential views.
- Metric scale depends on the stated A4 dimensions and manually selected page
  corners. The code does not independently verify the paper size.
- The derived intrinsics are estimated from this A4 multi-view set. They are not
  a replacement for an independent calibration validation experiment.

Run from the Assignment 7 project root:
    python src/validate_module6_metric_stereo.py

Required files:
    references/module6/view1.jpeg ... view4.jpeg
    references/module6/a4_boundary_corners.json
    references/module2/camera_calibration_module2.npz

Outputs:
    outputs/module6_validation/a4_metric_stereo_validation.json
    outputs/module6_validation/a4_refined_calibration.npz
    outputs/module6_validation/view1_view2_triangulated_points.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE6_DIR = ROOT / "references" / "module6"
MODULE2_DIR = ROOT / "references" / "module2"
OUTPUT_DIR = ROOT / "outputs" / "module6_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_FILES = [MODULE6_DIR / f"view{i}.jpeg" for i in range(1, 5)]
CORNERS_FILE = MODULE6_DIR / "a4_boundary_corners.json"
INITIAL_CALIBRATION_FILE = MODULE2_DIR / "camera_calibration_module2.npz"

# User-confirmed A4 sheet, photographed in landscape orientation.
A4_WIDTH_MM = 297.0
A4_HEIGHT_MM = 210.0

SIFT_FEATURES = 8000
LOWE_RATIO = 0.75
RANSAC_THRESHOLD_PX = 3.0


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file was not found: {path}")


def load_inputs() -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    for path in IMAGE_FILES + [CORNERS_FILE, INITIAL_CALIBRATION_FILE]:
        require_file(path)

    images = []
    for path in IMAGE_FILES:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"OpenCV could not read image: {path}")
        images.append(image)

    image_sizes = {image.shape[1::-1] for image in images}
    if len(image_sizes) != 1:
        raise ValueError(f"All images must have the same resolution; got {image_sizes}")
    image_size = next(iter(image_sizes))

    corner_data = json.loads(CORNERS_FILE.read_text(encoding="utf-8"))
    corners = corner_data.get("corners", corner_data)
    corner_order = ["top_left", "top_right", "bottom_right", "bottom_left"]
    reference_corners = np.asarray([corners[name] for name in corner_order], dtype=np.float32)
    if reference_corners.shape != (4, 2):
        raise ValueError("Expected four A4 boundary corners in TL, TR, BR, BL order")

    calibration = np.load(INITIAL_CALIBRATION_FILE)
    initial_K = calibration["camera_matrix"].astype(np.float64)
    initial_dist = calibration["dist_coeffs"].astype(np.float64)

    # Check resolution compatibility before reusing the old calibration as a seed.
    stored_size = tuple(int(v) for v in calibration["image_size"].reshape(-1))
    if stored_size != image_size:
        raise ValueError(
            f"Module 2 calibration resolution {stored_size} does not match Module 6 images {image_size}."
        )
    return images, reference_corners, initial_K, initial_dist


def polygon_mask(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return np.asarray(
        [cv2.pointPolygonTest(polygon, (float(p[0]), float(p[1])), False) >= 0 for p in points],
        dtype=bool,
    )


def match_reference_to_view(
    reference_image: np.ndarray,
    target_image: np.ndarray,
    reference_corners: np.ndarray,
    sift: cv2.SIFT,
) -> dict[str, Any]:
    """Return robust correspondences restricted to the physical A4 sheet."""
    ref_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target_image, cv2.COLOR_BGR2GRAY)
    kp_ref, desc_ref = sift.detectAndCompute(ref_gray, None)
    kp_target, desc_target = sift.detectAndCompute(target_gray, None)
    if desc_ref is None or desc_target is None:
        raise RuntimeError("SIFT could not find descriptors in one of the views")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(desc_ref, desc_target, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < LOWE_RATIO * n.distance]
    if len(good) < 8:
        raise RuntimeError(f"Too few SIFT matches: {len(good)}")

    points_ref = np.float32([kp_ref[m.queryIdx].pt for m in good])
    points_target = np.float32([kp_target[m.trainIdx].pt for m in good])
    H_ref_to_target, ransac_mask = cv2.findHomography(
        points_ref, points_target, cv2.RANSAC, RANSAC_THRESHOLD_PX
    )
    if H_ref_to_target is None or ransac_mask is None:
        raise RuntimeError("RANSAC homography estimation failed")

    ransac_inliers = ransac_mask.ravel().astype(bool)
    points_ref = points_ref[ransac_inliers]
    points_target = points_target[ransac_inliers]

    target_corners = cv2.perspectiveTransform(
        reference_corners.reshape(-1, 1, 2), H_ref_to_target
    ).reshape(-1, 2)
    keep = polygon_mask(points_ref, reference_corners) & polygon_mask(points_target, target_corners)
    points_ref = points_ref[keep]
    points_target = points_target[keep]
    if len(points_ref) < 20:
        raise RuntimeError(f"Too few on-sheet correspondences after filtering: {len(points_ref)}")

    return {
        "points_ref": points_ref.astype(np.float32),
        "points_target": points_target.astype(np.float32),
        "homography": H_ref_to_target.astype(np.float64),
        "good_matches": len(good),
        "homography_inliers": int(ransac_inliers.sum()),
        "on_sheet_matches": int(len(points_ref)),
    }


def map_reference_pixels_to_a4(
    points: np.ndarray, H_image_to_a4: np.ndarray
) -> np.ndarray:
    return cv2.perspectiveTransform(
        np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), H_image_to_a4
    ).reshape(-1, 2)


def make_calibration_observations(
    pair_data: list[dict[str, Any]],
    include_pair_indices: list[int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build one anchor-view observation and one target-view observation per pair."""
    source_points = np.vstack([pair_data[i]["points_ref"] for i in include_pair_indices])
    source_object_xy = np.vstack([pair_data[i]["object_xy"] for i in include_pair_indices])

    # Remove duplicate source pixels before adding the reference image as one view.
    _, unique_indices = np.unique(np.round(source_points).astype(np.int32), axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    source_points = source_points[unique_indices]
    source_object_xy = source_object_xy[unique_indices]

    object_points = [
        np.column_stack([source_object_xy, np.zeros(len(source_object_xy))]).astype(np.float32)
    ]
    image_points = [source_points.reshape(-1, 1, 2).astype(np.float32)]

    for index in include_pair_indices:
        item = pair_data[index]
        object_points.append(
            np.column_stack([item["object_xy"], np.zeros(len(item["object_xy"]))]).astype(np.float32)
        )
        image_points.append(item["points_target"].reshape(-1, 1, 2).astype(np.float32))
    return object_points, image_points


def calibrate_from_a4_views(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    initial_K: np.ndarray,
    initial_dist: np.ndarray,
):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        initial_K.copy(),
        initial_dist.copy(),
        flags=0,
        criteria=criteria,
    )
    return float(rms), K, dist, rvecs, tvecs


def pose_reprojection_stats(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> dict[str, float]:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_points.reshape(-1, 2), axis=1)
    return {
        "n": int(len(errors)),
        "mean_px": float(errors.mean()),
        "median_px": float(np.median(errors)),
        "rmse_px": float(np.sqrt(np.mean(errors**2))),
        "max_px": float(errors.max()),
    }


def holdout_validation(
    pair_data: list[dict[str, Any]],
    image_size: tuple[int, int],
    initial_K: np.ndarray,
    initial_dist: np.ndarray,
) -> list[dict[str, Any]]:
    """Calibrate from two non-held-out moving views and test the third view."""
    results = []
    for holdout_index in range(3):
        training_indices = [i for i in range(3) if i != holdout_index]
        object_points, image_points = make_calibration_observations(pair_data, training_indices)
        train_rms, K, dist, _, _ = calibrate_from_a4_views(
            object_points, image_points, image_size, initial_K, initial_dist
        )

        heldout = pair_data[holdout_index]
        obj_xy = heldout["object_xy"]
        obj3 = np.column_stack([obj_xy, np.zeros(len(obj_xy))]).astype(np.float32)
        img2 = heldout["points_target"].reshape(-1, 1, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(
            obj3, img2, K, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise RuntimeError(f"PnP failed for holdout view {holdout['view']}")
        stats = pose_reprojection_stats(obj3, img2, rvec, tvec, K, dist)
        results.append(
            {
                "held_out_view": int(heldout["view"]),
                "training_views": [1] + [int(pair_data[i]["view"]) for i in training_indices],
                "training_calibration_rms_px": train_rms,
                "heldout_pose_reprojection": stats,
                "estimated_fx_px": float(K[0, 0]),
                "estimated_fy_px": float(K[1, 1]),
            }
        )
    return results


def main() -> None:
    images, reference_corners, initial_K, initial_dist = load_inputs()
    image_size = (images[0].shape[1], images[0].shape[0])

    # Map the four manually verified A4 corners to metric plane coordinates.
    a4_corners = np.asarray(
        [[0.0, 0.0], [A4_WIDTH_MM, 0.0], [A4_WIDTH_MM, A4_HEIGHT_MM], [0.0, A4_HEIGHT_MM]],
        dtype=np.float32,
    )
    H_reference_to_a4 = cv2.getPerspectiveTransform(reference_corners, a4_corners)

    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    pair_data = []
    for target_index in range(1, 4):
        item = match_reference_to_view(images[0], images[target_index], reference_corners, sift)
        item["object_xy"] = map_reference_pixels_to_a4(item["points_ref"], H_reference_to_a4)
        item["view"] = target_index + 1
        pair_data.append(item)

    all_object_points, all_image_points = make_calibration_observations(pair_data, [0, 1, 2])
    rms, K, dist, rvecs, tvecs = calibrate_from_a4_views(
        all_object_points, all_image_points, image_size, initial_K, initial_dist
    )

    view_poses = []
    rotations = []
    camera_centres = []
    view_stats = []
    for view_index, (objp, imgp, rvec, tvec) in enumerate(
        zip(all_object_points, all_image_points, rvecs, tvecs), start=1
    ):
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec.reshape(3, 1)).reshape(3)
        rotations.append(R)
        camera_centres.append(C)
        stats = pose_reprojection_stats(objp, imgp, rvec, tvec, K, dist)
        view_stats.append({"view": view_index, **stats, "camera_centre_mm": C.tolist()})
        view_poses.append(
            {"view": view_index, "rotation": R.tolist(), "translation_mm": tvec.reshape(3).tolist(), "camera_centre_mm": C.tolist()}
        )

    # Triangulate SIFT correspondences between View 1 and View 2.
    pair12 = pair_data[0]
    p1_raw = pair12["points_ref"]
    p2_raw = pair12["points_target"]
    p1_undist = cv2.undistortPoints(p1_raw.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    p2_undist = cv2.undistortPoints(p2_raw.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    P1 = K @ np.column_stack([rotations[0], tvecs[0].reshape(3)])
    P2 = K @ np.column_stack([rotations[1], tvecs[1].reshape(3)])
    X_h = cv2.triangulatePoints(P1, P2, p1_undist.T, p2_undist.T).T
    X_world = X_h[:, :3] / X_h[:, 3:4]

    projected1, _ = cv2.projectPoints(X_world, rvecs[0], tvecs[0], K, dist)
    projected2, _ = cv2.projectPoints(X_world, rvecs[1], tvecs[1], K, dist)
    reproj1 = np.linalg.norm(projected1.reshape(-1, 2) - p1_raw, axis=1)
    reproj2 = np.linalg.norm(projected2.reshape(-1, 2) - p2_raw, axis=1)
    X_camera1 = (rotations[0] @ X_world.T + tvecs[0].reshape(3, 1)).T
    X_camera2 = (rotations[1] @ X_world.T + tvecs[1].reshape(3, 1)).T
    known_xy = pair12["object_xy"]
    plane_xy_error = np.linalg.norm(X_world[:, :2] - known_xy, axis=1)
    abs_plane_z = np.abs(X_world[:, 2])
    baseline = float(np.linalg.norm(camera_centres[1] - camera_centres[0]))
    # Relative transform maps coordinates from the View 1 camera frame to View 2.
    R_21 = rotations[1] @ rotations[0].T
    t_21 = tvecs[1].reshape(3) - R_21 @ tvecs[0].reshape(3)

    holdout_stats = holdout_validation(pair_data, image_size, initial_K, initial_dist)

    validation = {
        "method": "Metric planar multi-view calibration and two-view triangulation using the known A4 sheet",
        "paper_assumption_mm": {"width": A4_WIDTH_MM, "height": A4_HEIGHT_MM, "orientation": "landscape"},
        "views_are_sequential": True,
        "not_a_fixed_simultaneous_stereo_rig": True,
        "initial_module2_camera_matrix": initial_K.tolist(),
        "refined_camera_matrix": K.tolist(),
        "refined_distortion_coefficients": dist.reshape(-1).tolist(),
        "calibration_image_size": list(image_size),
        "calibration_training_rms_px": rms,
        "per_view_reprojection": view_stats,
        "leave_one_view_out_validation": holdout_stats,
        "view1_to_view2_triangulation": {
            "relative_rotation_view1_to_view2": R_21.tolist(),
            "relative_translation_view1_to_view2_mm": t_21.tolist(),
            "relative_translation_norm_mm": float(np.linalg.norm(t_21)),
            "good_matches": pair12["good_matches"],
            "ransac_inliers": pair12["homography_inliers"],
            "on_sheet_correspondences": int(len(p1_raw)),
            "camera_baseline_mm": baseline,
            "depth_camera1_mm": {
                "min": float(X_camera1[:, 2].min()),
                "median": float(np.median(X_camera1[:, 2])),
                "mean": float(X_camera1[:, 2].mean()),
                "max": float(X_camera1[:, 2].max()),
            },
            "depth_camera2_mm": {
                "min": float(X_camera2[:, 2].min()),
                "median": float(np.median(X_camera2[:, 2])),
                "mean": float(X_camera2[:, 2].mean()),
                "max": float(X_camera2[:, 2].max()),
            },
            "triangulation_reprojection_error_view1_px": {
                "mean": float(reproj1.mean()), "rmse": float(np.sqrt(np.mean(reproj1**2)))
            },
            "triangulation_reprojection_error_view2_px": {
                "mean": float(reproj2.mean()), "rmse": float(np.sqrt(np.mean(reproj2**2)))
            },
            "triangulated_points_vs_known_A4_plane": {
                "absolute_plane_z_mm_median": float(np.median(abs_plane_z)),
                "absolute_plane_z_mm_mean": float(abs_plane_z.mean()),
                "absolute_plane_z_mm_p95": float(np.percentile(abs_plane_z, 95)),
                "xy_error_from_plane_mapping_mm_median": float(np.median(plane_xy_error)),
                "xy_error_from_plane_mapping_mm_p95": float(np.percentile(plane_xy_error, 95)),
            },
        },
        "caveats": [
            "The metric scale is anchored by the assumed A4 sheet dimensions and four manually selected page corners.",
            "The refined camera intrinsics were estimated from these four views; independent calibration data should be used for a stronger final validation if available.",
            "The images are sequential views from one camera, not simultaneous left/right captures from a fixed stereo rig.",
            "This diagnostic validates camera geometry and point triangulation; a separate measured object is still needed for final object-size accuracy reporting.",
        ],
    }

    json_path = OUTPUT_DIR / "a4_metric_stereo_validation.json"
    json_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    np.savez(
        OUTPUT_DIR / "a4_refined_calibration.npz",
        camera_matrix=K,
        dist_coeffs=dist,
        image_size=np.asarray(image_size, dtype=np.int32),
        rms=np.asarray(rms),
    )
    csv_path = OUTPUT_DIR / "view1_view2_triangulated_points.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "X_world_mm", "Y_world_mm", "Z_world_mm",
            "Z_camera1_mm", "Z_camera2_mm",
            "reprojection_error_view1_px", "reprojection_error_view2_px",
            "plane_xy_error_mm", "absolute_plane_z_mm",
        ])
        for i in range(len(X_world)):
            writer.writerow([
                *X_world[i].tolist(), float(X_camera1[i, 2]), float(X_camera2[i, 2]),
                float(reproj1[i]), float(reproj2[i]), float(plane_xy_error[i]), float(abs_plane_z[i]),
            ])

    poses_path = OUTPUT_DIR / "metric_camera_poses.json"
    poses_path.write_text(
        json.dumps({"camera_matrix": K.tolist(), "distortion_coefficients": dist.reshape(-1).tolist(), "poses": view_poses}, indent=2),
        encoding="utf-8",
    )

    print(f"A4 metric calibration RMS: {rms:.3f} px")
    print("Refined camera matrix:")
    print(K)
    print("Per-view mean reprojection errors:")
    for item in view_stats:
        print(f"  View {item['view']}: {item['mean_px']:.3f} px ({item['n']} points)")
    print("Leave-one-view-out validation:")
    for item in holdout_stats:
        print(
            f"  Holdout View {item['held_out_view']}: "
            f"mean {item['heldout_pose_reprojection']['mean_px']:.3f} px, "
            f"median {item['heldout_pose_reprojection']['median_px']:.3f} px"
        )
    print(f"View 1 -> View 2 baseline: {baseline:.2f} mm")
    print(
        "Median depth: "
        f"View 1 camera {np.median(X_camera1[:, 2]):.2f} mm; "
        f"View 2 camera {np.median(X_camera2[:, 2]):.2f} mm"
    )
    print(
        "Triangulation reprojection mean: "
        f"View 1 {reproj1.mean():.3f} px; View 2 {reproj2.mean():.3f} px"
    )
    print(f"Saved validation: {json_path}")
    print(f"Saved triangulated points: {csv_path}")
    print(f"Saved camera poses: {poses_path}")


if __name__ == "__main__":
    main()
