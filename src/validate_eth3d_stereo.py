#!/usr/bin/env python3
"""Run a reproducible rectification/disparity sanity check on ETH3D frame 40."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from eth3d_stereo import (  # noqa: E402
    load_eth3d_sequence,
    compute_eth3d_disparity,
    depth_map_from_disparity,
    depth_preview,
)
from stereo_geometry import disparity_preview  # noqa: E402


def median_vertical_match_error(left_gray, right_gray):
    """Use SIFT ratio-test matches and return their median |vertical error|."""
    if not hasattr(cv2, "SIFT_create"):
        return {"feature": "SIFT unavailable", "matches": 0, "median_abs_vertical_error_px": None}
    detector = cv2.SIFT_create(nfeatures=2000)
    key_l, desc_l = detector.detectAndCompute(left_gray, None)
    key_r, desc_r = detector.detectAndCompute(right_gray, None)
    if desc_l is None or desc_r is None or len(desc_l) < 2 or len(desc_r) < 2:
        return {"feature": "SIFT", "matches": 0, "median_abs_vertical_error_px": None}
    pairs = cv2.BFMatcher().knnMatch(desc_l, desc_r, k=2)
    good = [m for m, n in pairs if m.distance < 0.72 * n.distance]
    if not good:
        return {"feature": "SIFT", "matches": 0, "median_abs_vertical_error_px": None}
    errors = [abs(key_l[m.queryIdx].pt[1] - key_r[m.trainIdx].pt[1]) for m in good]
    return {
        "feature": "SIFT",
        "matches": len(good),
        "median_abs_vertical_error_px": float(np.median(errors)),
        "p90_abs_vertical_error_px": float(np.percentile(errors, 90)),
    }


def main():
    dataset_root = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    output_dir = PROJECT_ROOT / "outputs" / "eth3d"
    output_dir.mkdir(parents=True, exist_ok=True)
    sequence = load_eth3d_sequence(dataset_root)
    index = 40 if sequence.frame_count > 40 else sequence.frame_count // 2

    raw_left, raw_right = sequence._read_and_prepare_pair(index)
    frame = sequence.get_rectified_pair(index)
    raw_metrics = median_vertical_match_error(
        cv2.cvtColor(raw_left, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(raw_right, cv2.COLOR_BGR2GRAY),
    )
    rect_metrics = median_vertical_match_error(
        cv2.cvtColor(frame.left_rectified, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(frame.right_rectified, cv2.COLOR_BGR2GRAY),
    )

    disparity = compute_eth3d_disparity(
        frame.left_rectified, frame.right_rectified,
        num_disparities=128, block_size=5,
    )
    xyz, valid = depth_map_from_disparity(disparity, sequence.Q)
    depth_values = xyz[:, :, 2][valid]
    if depth_values.size == 0:
        raise RuntimeError("No valid positive depth was reconstructed in the test frame.")

    rectified_pair = np.hstack([frame.left_rectified, frame.right_rectified])
    cv2.imwrite(str(output_dir / f"frame_{index:03d}_rectified_pair.png"), rectified_pair)
    cv2.imwrite(str(output_dir / f"frame_{index:03d}_disparity.png"), disparity_preview(disparity))
    cv2.imwrite(str(output_dir / f"frame_{index:03d}_depth_preview.png"), depth_preview(disparity, sequence.Q))

    result = {
        "dataset": "ETH3D sfm_lab_room_1",
        "frame_index": index,
        "timestamp_seconds": frame.timestamp,
        "frame_count": sequence.frame_count,
        "image_size_pixels": list(sequence.image_size),
        "left_camera": "camera 2 (rgb2)",
        "right_camera": "camera 1 (rgb)",
        "baseline_magnitude_in_calibration_units": sequence.baseline_units,
        "stereo_rectification_feature_check": {
            "raw_pair": raw_metrics,
            "rectified_pair": rect_metrics,
        },
        "stereosgbm": {
            "num_disparities": 128,
            "block_size": 5,
            "valid_positive_depth_fraction": float(valid.mean()),
            "median_depth_in_calibration_units": float(np.median(depth_values)),
            "depth_p05_p95_in_calibration_units": [
                float(np.percentile(depth_values, 5)),
                float(np.percentile(depth_values, 95)),
            ],
        },
        "note": "This is a processing sanity check, not independent room-dimension ground truth.",
    }
    (output_dir / f"frame_{index:03d}_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
