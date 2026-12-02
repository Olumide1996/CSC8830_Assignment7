#!/usr/bin/env python3
"""Measure the rectangular Grand Eats banner in the existing Module 6 views.

This is a proof-of-concept for Assignment 7 Problem 1 using two sequential
views from the original Module 6 capture. It is calibrated multi-view
triangulation, not a simultaneous fixed stereo rig. Use it only as a
preliminary demonstration unless the instructor accepts sequential views.

The four banner corners are manually identified in View 1. SIFT + RANSAC
estimates a planar image-to-image homography to transfer those points to
View 2. The calibrated camera poses from the A4 metric reconstruction are
then used to triangulate the four 3-D points and estimate the rectangle's
edge lengths and point depths.

Run from the Assignment 7 project root:
    python src/measure_module6_object.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "references" / "module6"
OUT_DIR = ROOT / "outputs" / "module6_validation"

VIEW1_PATH = REF_DIR / "view1.jpeg"
VIEW2_PATH = REF_DIR / "view2.jpeg"
A4_CORNERS_PATH = REF_DIR / "a4_boundary_corners.json"
POSES_PATH = OUT_DIR / "metric_camera_poses.json"

# Manually identified outer corners of the grey/maroon Grand Eats banner in
# View 1, ordered TL, TR, BR, BL. These are image pixels, not physical units.
BANNER_CORNERS_VIEW1 = np.asarray(
    [[48.0, 584.0], [524.0, 579.0], [521.0, 750.0], [43.0, 752.0]],
    dtype=np.float32,
)

SIFT_FEATURES = 8000
LOWE_RATIO = 0.75
RANSAC_THRESHOLD_PX = 3.0


def load_inputs():
    for path in (VIEW1_PATH, VIEW2_PATH, A4_CORNERS_PATH, POSES_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")
    view1 = cv2.imread(str(VIEW1_PATH), cv2.IMREAD_COLOR)
    view2 = cv2.imread(str(VIEW2_PATH), cv2.IMREAD_COLOR)
    if view1 is None or view2 is None:
        raise RuntimeError("Could not read View 1 or View 2.")
    if view1.shape != view2.shape:
        raise ValueError("View 1 and View 2 must have the same image size.")
    a4_json = json.loads(A4_CORNERS_PATH.read_text(encoding="utf-8"))
    corners = a4_json.get("corners", a4_json)
    a4_corners = np.asarray(
        [corners[k] for k in ("top_left", "top_right", "bottom_right", "bottom_left")],
        dtype=np.float32,
    )
    pose_json = json.loads(POSES_PATH.read_text(encoding="utf-8"))
    K = np.asarray(pose_json["camera_matrix"], dtype=np.float64)
    dist = np.asarray(pose_json["distortion_coefficients"], dtype=np.float64).reshape(-1, 1)
    poses = pose_json["poses"]
    if len(poses) < 2:
        raise ValueError("At least two metric camera poses are required.")
    pose1, pose2 = poses[0], poses[1]
    R1 = np.asarray(pose1["rotation"], dtype=np.float64)
    R2 = np.asarray(pose2["rotation"], dtype=np.float64)
    t1 = np.asarray(pose1["translation_mm"], dtype=np.float64).reshape(3, 1)
    t2 = np.asarray(pose2["translation_mm"], dtype=np.float64).reshape(3, 1)
    return view1, view2, a4_corners, K, dist, R1, t1, R2, t2


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    poly = polygon.astype(np.float32).reshape(-1, 1, 2)
    return np.asarray(
        [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in points],
        dtype=bool,
    )


def estimate_view_homography(view1: np.ndarray, view2: np.ndarray, a4_corners: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    gray1 = cv2.cvtColor(view1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(view2, cv2.COLOR_BGR2GRAY)
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        raise RuntimeError("SIFT could not compute descriptors for both views.")

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < LOWE_RATIO * n.distance]
    if len(good) < 8:
        raise RuntimeError(f"Only {len(good)} good SIFT matches were found.")

    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, RANSAC_THRESHOLD_PX)
    if H is None or mask is None:
        raise RuntimeError("RANSAC homography estimation failed.")
    inliers = mask.ravel().astype(bool)
    inlier_p1, inlier_p2 = p1[inliers], p2[inliers]

    # Restrict reported feature support to the physical A4 sheet.
    target_a4 = cv2.perspectiveTransform(a4_corners.reshape(-1, 1, 2), H).reshape(-1, 2)
    on_sheet = inside_polygon(inlier_p1, a4_corners) & inside_polygon(inlier_p2, target_a4)
    if int(on_sheet.sum()) < 20:
        raise RuntimeError("Too few inlier correspondences remain on the A4 sheet.")
    return H.astype(np.float64), len(good), int(inliers.sum()), int(on_sheet.sum())


def triangulate_points(points1: np.ndarray, points2: np.ndarray, K, dist, R1, t1, R2, t2):
    und1 = cv2.undistortPoints(points1.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    und2 = cv2.undistortPoints(points2.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    P1 = K @ np.hstack([R1, t1])
    P2 = K @ np.hstack([R2, t2])
    Xh = cv2.triangulatePoints(P1, P2, und1.T, und2.T).T
    if np.any(np.abs(Xh[:, 3]) < 1e-10):
        raise RuntimeError("Triangulation returned points at infinity.")
    X = Xh[:, :3] / Xh[:, 3:4]
    Xc1 = (R1 @ X.T + t1).T
    Xc2 = (R2 @ X.T + t2).T
    proj1, _ = cv2.projectPoints(X, cv2.Rodrigues(R1)[0], t1, K, dist)
    proj2, _ = cv2.projectPoints(X, cv2.Rodrigues(R2)[0], t2, K, dist)
    err1 = np.linalg.norm(proj1.reshape(-1, 2) - points1, axis=1)
    err2 = np.linalg.norm(proj2.reshape(-1, 2) - points2, axis=1)
    return X, Xc1, Xc2, err1, err2


def annotate(image: np.ndarray, points: np.ndarray, title: str, output_path: Path):
    out = image.copy()
    polygon = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [polygon], True, (0, 255, 0), 3, cv2.LINE_AA)
    for i, (x, y) in enumerate(np.round(points).astype(int), start=1):
        cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(out, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, title, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    view1, view2, a4_corners, K, dist, R1, t1, R2, t2 = load_inputs()

    if not np.all(inside_polygon(BANNER_CORNERS_VIEW1, a4_corners)):
        raise ValueError("One or more selected banner corners fall outside the A4 boundary.")

    H, good_matches, homography_inliers, on_sheet_matches = estimate_view_homography(view1, view2, a4_corners)
    corners2 = cv2.perspectiveTransform(BANNER_CORNERS_VIEW1.reshape(-1, 1, 2), H).reshape(-1, 2)

    X, Xc1, Xc2, reproj1, reproj2 = triangulate_points(
        BANNER_CORNERS_VIEW1, corners2, K, dist, R1, t1, R2, t2
    )
    edge_lengths = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
    width_mm = float((edge_lengths[0] + edge_lengths[2]) / 2.0)
    height_mm = float((edge_lengths[1] + edge_lengths[3]) / 2.0)
    camera_centres = [(-R1.T @ t1).reshape(3), (-R2.T @ t2).reshape(3)]
    baseline_mm = float(np.linalg.norm(camera_centres[1] - camera_centres[0]))

    # Planar-coordinate check: map the selected points to the known A4 plane.
    a4_metric = np.asarray([[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]], dtype=np.float32)
    H_to_plane = cv2.getPerspectiveTransform(a4_corners, a4_metric)
    xy_plane = cv2.perspectiveTransform(BANNER_CORNERS_VIEW1.reshape(-1, 1, 2), H_to_plane).reshape(-1, 2)
    plane_edges = np.linalg.norm(np.roll(xy_plane, -1, axis=0) - xy_plane, axis=1)

    results = {
        "object": "Rectangular Grand Eats printed banner panel (grey and maroon area; food photograph excluded)",
        "corner_order": ["top_left", "top_right", "bottom_right", "bottom_left"],
        "view1_corners_pixels_manual": BANNER_CORNERS_VIEW1.tolist(),
        "view2_corners_pixels_from_planar_homography": corners2.tolist(),
        "view1_to_view2_homography": H.tolist(),
        "matching": {
            "good_sift_matches": good_matches,
            "ransac_inliers": homography_inliers,
            "on_sheet_inliers": on_sheet_matches,
        },
        "metric_triangulation": {
            "edge_lengths_mm_top_right_bottom_left": edge_lengths.tolist(),
            "estimated_width_mm_average_opposite_edges": width_mm,
            "estimated_height_mm_average_opposite_edges": height_mm,
            "estimated_width_cm": width_mm / 10.0,
            "estimated_height_cm": height_mm / 10.0,
            "view1_depth_Z_mm_by_corner": Xc1[:, 2].tolist(),
            "view2_depth_Z_mm_by_corner": Xc2[:, 2].tolist(),
            "view1_euclidean_camera_range_mm_by_corner": [float(np.linalg.norm(X[i] - camera_centres[0])) for i in range(4)],
            "view2_euclidean_camera_range_mm_by_corner": [float(np.linalg.norm(X[i] - camera_centres[1])) for i in range(4)],
            "triangulated_3d_points_world_mm": X.tolist(),
            "mean_reprojection_error_view1_px": float(reproj1.mean()),
            "mean_reprojection_error_view2_px": float(reproj2.mean()),
            "max_reprojection_error_view1_px": float(reproj1.max()),
            "max_reprojection_error_view2_px": float(reproj2.max()),
            "baseline_between_sequential_view_positions_mm": baseline_mm,
        },
        "planar_reference_cross_check": {
            "edge_lengths_mm_top_right_bottom_left": plane_edges.tolist(),
            "average_width_mm": float((plane_edges[0] + plane_edges[2]) / 2.0),
            "average_height_mm": float((plane_edges[1] + plane_edges[3]) / 2.0),
            "note": "This is a consistency check using the known A4 plane, not independent ground truth."
        },
        "limitations": [
            "The two views are sequential images from one moving camera, not simultaneous images from a fixed two-camera stereo rig.",
            "The metric scale depends on the confirmed A4 dimensions and manually selected A4 boundary corners.",
            "The four banner corners were manually selected in View 1; dimension accuracy depends on that selection.",
            "The planar homography transfers corner correspondences because the banner lies on the flat A4 sheet."
        ],
    }

    json_path = OUT_DIR / "menu_panel_metric_measurement.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    annotate(view1, BANNER_CORNERS_VIEW1, "View 1: manually selected banner corners", OUT_DIR / "menu_panel_view1_annotated.jpg")
    annotate(view2, corners2, "View 2: homography-transferred banner corners", OUT_DIR / "menu_panel_view2_annotated.jpg")

    csv_path = OUT_DIR / "menu_panel_3d_corners.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["corner", "view1_u_px", "view1_v_px", "view2_u_px", "view2_v_px", "X_world_mm", "Y_world_mm", "Z_world_mm", "Z_camera1_mm", "Z_camera2_mm", "reprojection_view1_px", "reprojection_view2_px"])
        names = ["top_left", "top_right", "bottom_right", "bottom_left"]
        for i, name in enumerate(names):
            writer.writerow([name, *BANNER_CORNERS_VIEW1[i], *corners2[i], *X[i], Xc1[i, 2], Xc2[i, 2], reproj1[i], reproj2[i]])

    print(f"SIFT matches: {good_matches}; RANSAC inliers: {homography_inliers}; on-sheet inliers: {on_sheet_matches}")
    print(f"Estimated banner dimensions (triangulation): {width_mm:.2f} mm x {height_mm:.2f} mm")
    print("Individual edge lengths (mm), top/right/bottom/left:", np.round(edge_lengths, 2).tolist())
    print("View 1 corner Z depths (mm):", np.round(Xc1[:, 2], 2).tolist())
    print("View 2 corner Z depths (mm):", np.round(Xc2[:, 2], 2).tolist())
    print(f"Mean reprojection error: View 1 {reproj1.mean():.3f} px; View 2 {reproj2.mean():.3f} px")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
