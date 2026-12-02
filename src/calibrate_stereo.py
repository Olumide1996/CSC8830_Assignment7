#!/usr/bin/env python3
"""Calibrate a fixed stereo camera pair from paired checkerboard images.

Expected input layout (left and right filenames must match):
    calibration/stereo_left/pair_001.jpg
    calibration/stereo_right/pair_001.jpg
    ...

The default checkerboard is 5 x 8 INNER corners with 30 mm squares, matching
Module 2's final report. Change the command-line arguments if the printed
checkerboard is different. Calibration output units follow --square-mm.

Run from the Assignment 7 project root:
    python src/calibrate_stereo.py \
        --left-dir calibration/stereo_left \
        --right-dir calibration/stereo_right \
        --cols 5 --rows 8 --square-mm 30

Output:
    calibration/stereo_calibration.npz
    calibration/stereo_calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def image_files(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {folder}")
    return {p.name: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}


def detect_checkerboard(image: np.ndarray, pattern_size: tuple[int, int]):
    """Return subpixel checkerboard corners or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
        if found and corners is not None:
            return corners.astype(np.float32).reshape(-1, 1, 2)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found or corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.astype(np.float32).reshape(-1, 1, 2)


def calibrate_from_pairs(
    left_dir: Path,
    right_dir: Path,
    cols: int = 5,
    rows: int = 8,
    square_mm: float = 30.0,
    min_pairs: int = 8,
):
    if cols < 2 or rows < 2 or square_mm <= 0:
        raise ValueError("Checkerboard dimensions and square size must be positive.")
    left_files, right_files = image_files(left_dir), image_files(right_dir)
    common = sorted(set(left_files) & set(right_files))
    if not common:
        raise RuntimeError("No matching filenames found in the left and right calibration folders.")

    pattern_size = (cols, rows)
    obj_template = np.zeros((rows * cols, 3), np.float32)
    obj_template[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    object_points, left_points, right_points = [], [], []
    image_size = None
    rejected = []

    for filename in common:
        left = cv2.imread(str(left_files[filename]))
        right = cv2.imread(str(right_files[filename]))
        if left is None or right is None:
            rejected.append((filename, "could not read both images"))
            continue
        if left.shape[:2] != right.shape[:2]:
            rejected.append((filename, "left/right image sizes differ"))
            continue
        size = (left.shape[1], left.shape[0])
        if image_size is None:
            image_size = size
        elif size != image_size:
            rejected.append((filename, "image size differs from previous pairs"))
            continue

        corners_l = detect_checkerboard(left, pattern_size)
        corners_r = detect_checkerboard(right, pattern_size)
        if corners_l is None or corners_r is None:
            rejected.append((filename, "checkerboard not detected in both images"))
            continue

        object_points.append(obj_template.copy())
        left_points.append(corners_l)
        right_points.append(corners_r)
        print(f"Accepted pair: {filename}")

    if len(object_points) < min_pairs:
        details = "\n".join(f"  {name}: {reason}" for name, reason in rejected)
        raise RuntimeError(
            f"Only {len(object_points)} valid stereo pairs; at least {min_pairs} are required.\n"
            f"Check board pattern ({cols}x{rows} inner corners), square size, focus, and matching filenames.\n{details}"
        )

    assert image_size is not None
    mono_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(object_points, left_points, image_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(object_points, right_points, image_size, None, None)

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    stereo_rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        object_points,
        left_points,
        right_points,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=mono_criteria,
        flags=stereo_flags,
    )

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )

    baseline = float(np.linalg.norm(T))
    result = {
        "accepted_pairs": len(object_points),
        "rejected_pairs": [{"filename": n, "reason": why} for n, why in rejected],
        "board_inner_corners": [cols, rows],
        "square_size_mm": float(square_mm),
        "image_size_width_height": list(image_size),
        "left_mono_rms_px": float(rms_l),
        "right_mono_rms_px": float(rms_r),
        "stereo_rms_px": float(stereo_rms),
        "baseline_mm": baseline,
        "rotation_left_to_right": R.tolist(),
        "translation_left_to_right_mm": T.reshape(3).tolist(),
        "camera_matrix_left": K1.tolist(),
        "camera_matrix_right": K2.tolist(),
        "essential_matrix": E.tolist(),
        "fundamental_matrix": F.tolist(),
        "valid_roi_left": list(map(int, roi1)),
        "valid_roi_right": list(map(int, roi2)),
    }

    output_npz = left_dir.parent / "stereo_calibration.npz"
    output_json = left_dir.parent / "stereo_calibration.json"
    np.savez_compressed(
        output_npz,
        K1=K1,
        D1=D1,
        K2=K2,
        D2=D2,
        R=R,
        T=T,
        E=E,
        F=F,
        R1=R1,
        R2=R2,
        P1=P1,
        P2=P2,
        Q=Q,
        image_size=np.asarray(image_size, dtype=np.int32),
        baseline_mm=np.asarray(baseline, dtype=np.float64),
        square_size_mm=np.asarray(square_mm, dtype=np.float64),
        stereo_rms=np.asarray(stereo_rms, dtype=np.float64),
    )
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nSTEREO CALIBRATION COMPLETE")
    print(f"Accepted pairs: {len(object_points)}")
    print(f"Image size: {image_size[0]} x {image_size[1]}")
    print(f"Left mono RMS: {rms_l:.4f} px")
    print(f"Right mono RMS: {rms_r:.4f} px")
    print(f"Stereo RMS: {stereo_rms:.4f} px")
    print(f"Baseline: {baseline:.2f} mm")
    print(f"Saved: {output_npz}")
    print(f"Saved: {output_json}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Calibrate a left/right stereo camera pair.")
    parser.add_argument("--left-dir", type=Path, default=Path("calibration/stereo_left"))
    parser.add_argument("--right-dir", type=Path, default=Path("calibration/stereo_right"))
    parser.add_argument("--cols", type=int, default=5, help="Checkerboard inner-corner columns")
    parser.add_argument("--rows", type=int, default=8, help="Checkerboard inner-corner rows")
    parser.add_argument("--square-mm", type=float, default=30.0, help="Printed square size in millimeters")
    parser.add_argument("--min-pairs", type=int, default=8)
    args = parser.parse_args()
    calibrate_from_pairs(args.left_dir, args.right_dir, args.cols, args.rows, args.square_mm, args.min_pairs)


if __name__ == "__main__":
    main()
