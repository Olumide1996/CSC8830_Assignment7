#!/usr/bin/env python3
"""Reusable calibrated-stereo geometry for Assignment 7.

All 3-D outputs use the metric unit used for the checkerboard square size during
stereo calibration. The provided calibration command uses millimeters.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class StereoCalibration:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    image_size: tuple[int, int]
    baseline_mm: float


def load_stereo_calibration(path_or_bytes) -> StereoCalibration:
    """Load .npz calibration from a path or bytes-like object."""
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        import io
        data = np.load(io.BytesIO(path_or_bytes))
    else:
        data = np.load(str(path_or_bytes))
    required = {"K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q", "image_size"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Stereo calibration is missing fields: {', '.join(sorted(missing))}. Re-run calibrate_stereo.py.")
    size = tuple(int(v) for v in data["image_size"].reshape(-1))
    if len(size) != 2:
        raise ValueError("image_size must be [width, height].")
    baseline = float(data["baseline_mm"]) if "baseline_mm" in data.files else float(np.linalg.norm(data["T"]))
    return StereoCalibration(
        K1=data["K1"].astype(np.float64), D1=data["D1"].astype(np.float64),
        K2=data["K2"].astype(np.float64), D2=data["D2"].astype(np.float64),
        R=data["R"].astype(np.float64), T=data["T"].astype(np.float64),
        R1=data["R1"].astype(np.float64), R2=data["R2"].astype(np.float64),
        P1=data["P1"].astype(np.float64), P2=data["P2"].astype(np.float64),
        Q=data["Q"].astype(np.float64), image_size=size, baseline_mm=baseline,
    )


def _validate_pair(left: np.ndarray, right: np.ndarray, calibration: StereoCalibration):
    if left is None or right is None:
        raise ValueError("Both left and right images are required.")
    if left.shape[:2] != right.shape[:2]:
        raise ValueError("Left and right image dimensions must match.")
    expected = (calibration.image_size[1], calibration.image_size[0])
    if left.shape[:2] != expected:
        raise ValueError(
            f"Image size is {left.shape[1]}x{left.shape[0]}, but calibration expects "
            f"{calibration.image_size[0]}x{calibration.image_size[1]}. Capture at the calibrated resolution."
        )


def rectify_pair(left: np.ndarray, right: np.ndarray, calibration: StereoCalibration):
    """Undistort and rectify a left/right image pair."""
    _validate_pair(left, right, calibration)
    w, h = calibration.image_size
    map1x, map1y = cv2.initUndistortRectifyMap(
        calibration.K1, calibration.D1, calibration.R1, calibration.P1, (w, h), cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        calibration.K2, calibration.D2, calibration.R2, calibration.P2, (w, h), cv2.CV_32FC1
    )
    left_rect = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR)
    return left_rect, right_rect


def compute_disparity(
    left_rect: np.ndarray,
    right_rect: np.ndarray,
    num_disparities: int = 128,
    block_size: int = 5,
):
    """Compute left-view disparity with StereoSGBM. Disparity is in pixels."""
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError("num_disparities must be a positive multiple of 16.")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3.")
    if left_rect.shape[:2] != right_rect.shape[:2]:
        raise ValueError("Rectified images must have the same dimensions.")
    gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY) if left_rect.ndim == 3 else left_rect
    gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY) if right_rect.ndim == 3 else right_rect
    channels = 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=int(num_disparities),
        blockSize=int(block_size),
        P1=8 * channels * block_size * block_size,
        P2=32 * channels * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0
    return disparity


def reproject_point(x: float, y: float, disparity: float, Q: np.ndarray) -> np.ndarray:
    """Reproject one rectified left pixel plus disparity into 3-D."""
    if not np.isfinite(disparity) or disparity <= 0:
        raise ValueError("No reliable positive disparity at this point. Choose a textured point away from object boundaries.")
    q = np.asarray(Q, dtype=np.float64)
    vector = q @ np.array([float(x), float(y), float(disparity), 1.0], dtype=np.float64)
    if not np.isfinite(vector).all() or abs(vector[3]) < 1e-10:
        raise ValueError("The selected point cannot be triangulated (invalid homogeneous scale).")
    xyz = vector[:3] / vector[3]
    if not np.isfinite(xyz).all() or xyz[2] <= 0:
        raise ValueError("Triangulation returned a non-positive depth. Check camera order and stereo calibration.")
    return xyz


def sample_disparity(disparity_map: np.ndarray, x: float, y: float, radius: int = 4) -> float:
    """Use the median valid disparity, expanding the patch if the click is near a weak match."""
    h, w = disparity_map.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < w and 0 <= yi < h):
        raise ValueError("Selected point is outside the image.")

    # Start locally to avoid mixing foreground/background depths. Expand only
    # when the local patch has too few valid stereo matches.
    radii = sorted(set([max(2, int(radius)), 8, 12, 18, 24]))
    for current_radius in radii:
        x0, x1 = max(0, xi - current_radius), min(w, xi + current_radius + 1)
        y0, y1 = max(0, yi - current_radius), min(h, yi + current_radius + 1)
        patch = disparity_map[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0.5)]
        if valid.size >= 5:
            return float(np.median(valid))

    raise ValueError(
        "No reliable stereo depth was found within 24 pixels of this point. "
        "Move the point onto a textured part of the object, away from blank walls, "
        "strong edges, reflections, or occlusions."
    )


def triangulate_clicked_points(points_xy, disparity_map: np.ndarray, Q: np.ndarray, radius: int = 4):
    """Return Nx3 3-D points and the sampled disparities for selected pixels."""
    points_3d, disparities = [], []
    for x, y in points_xy:
        d = sample_disparity(disparity_map, x, y, radius=radius)
        point = reproject_point(x, y, d, Q)
        points_3d.append(point)
        disparities.append(d)
    return np.asarray(points_3d, dtype=np.float64), np.asarray(disparities, dtype=np.float64)


def distance_3d(point_a: np.ndarray, point_b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(point_a, dtype=float) - np.asarray(point_b, dtype=float)))


def polygon_edge_lengths(points_3d: np.ndarray, closed: bool = True) -> list[float]:
    points = np.asarray(points_3d, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("At least two 3-D points are required.")
    edge_count = len(points) if closed and len(points) >= 3 else len(points) - 1
    return [distance_3d(points[i], points[(i + 1) % len(points)]) for i in range(edge_count)]


def disparity_preview(disparity_map: np.ndarray) -> np.ndarray:
    """Create a normalized color preview; this is only for visualization."""
    valid = disparity_map > 0.5
    preview = np.zeros(disparity_map.shape, dtype=np.uint8)
    if np.any(valid):
        vals = disparity_map[valid]
        lo, hi = np.percentile(vals, [5, 95])
        if hi > lo:
            scaled = np.clip((disparity_map - lo) / (hi - lo), 0, 1)
            preview = (scaled * 255).astype(np.uint8)
    return cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
