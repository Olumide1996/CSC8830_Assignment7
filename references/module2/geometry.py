"""Perspective-projection geometry for planar metric measurement.

Assumption for the primary assignment experiment:
- The measured target lies on a plane parallel to the camera image plane.
- The perpendicular distance Z from camera center to the target plane is known.
- Camera intrinsics K are obtained from OpenCV calibration.
- Distortion is removed before applying the pinhole equations.
"""
from __future__ import annotations
import numpy as np
import cv2


def undistort_points(points_px: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix)
    return out.reshape(-1, 2)


def pixel_to_camera_plane(points_px: np.ndarray, z_m: float, camera_matrix: np.ndarray,
                          dist_coeffs: np.ndarray) -> np.ndarray:
    """Map distorted image pixels to metric XYZ on plane Z=z_m.

    For a point on Z=constant plane, x=(u-cx)Z/fx and y=(v-cy)Z/fy.
    """
    if z_m <= 0:
        raise ValueError("z_m must be positive")
    pts = undistort_points(points_px, camera_matrix, dist_coeffs)
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    xyz = np.empty((len(pts), 3), dtype=np.float64)
    xyz[:, 0] = (pts[:, 0] - cx) * z_m / fx
    xyz[:, 1] = (pts[:, 1] - cy) * z_m / fy
    xyz[:, 2] = z_m
    return xyz


def measure_segment(p1_px, p2_px, z_m, camera_matrix, dist_coeffs) -> float:
    xyz = pixel_to_camera_plane(np.asarray([p1_px, p2_px]), z_m, camera_matrix, dist_coeffs)
    return float(np.linalg.norm(xyz[1] - xyz[0]))


def error_statistics(true_values_m: np.ndarray, estimated_values_m: np.ndarray) -> dict:
    true_v = np.asarray(true_values_m, dtype=float)
    est_v = np.asarray(estimated_values_m, dtype=float)
    if true_v.shape != est_v.shape or true_v.size == 0:
        raise ValueError("true and estimated arrays must have the same nonzero shape")
    err = est_v - true_v
    abs_err = np.abs(err)
    pct = np.divide(abs_err, np.abs(true_v), out=np.full_like(abs_err, np.nan), where=true_v != 0) * 100.0
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {
        "n": int(true_v.size),
        "mean_error_m": float(np.mean(err)),
        "mean_absolute_error_m": float(np.mean(abs_err)),
        "rmse_m": rmse,
        "max_absolute_error_m": float(np.max(abs_err)),
        "mean_absolute_percent_error": float(np.nanmean(pct)),
        "std_error_m": float(np.std(err, ddof=1)) if err.size > 1 else 0.0,
        "min_percent_error": float(np.nanmin(pct)),
        "max_percent_error": float(np.nanmax(pct)),
    }
