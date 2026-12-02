from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from eth3d_stereo import (  # noqa: E402
    load_eth3d_sequence,
    compute_eth3d_disparity,
    depth_map_from_disparity,
)


def test_eth3d_loader_and_rectification():
    dataset = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    if not dataset.exists():
        return
    sequence = load_eth3d_sequence(dataset)
    assert sequence.frame_count == 263
    assert sequence.image_size == (741, 460)
    assert np.isclose(sequence.baseline_units, 0.08991038, atol=1e-5)

    pair = sequence.get_rectified_pair(40)
    assert pair.left_rectified.shape[:2] == (460, 741)
    assert pair.right_rectified.shape[:2] == (460, 741)
    assert pair.timestamp == sequence.timestamps[40]


def test_eth3d_sample_disparity_has_valid_positive_depth():
    dataset = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    if not dataset.exists():
        return
    sequence = load_eth3d_sequence(dataset)
    pair = sequence.get_rectified_pair(40)
    disparity = compute_eth3d_disparity(
        pair.left_rectified, pair.right_rectified,
        num_disparities=128, block_size=5,
    )
    points, valid = depth_map_from_disparity(disparity, sequence.Q)
    assert valid.mean() > 0.25
    assert np.isfinite(points[valid]).all()
    assert np.all(points[:, :, 2][valid] > 0)
