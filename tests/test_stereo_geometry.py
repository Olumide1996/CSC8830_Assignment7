import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_geometry import reproject_point, polygon_edge_lengths, distance_3d
from room_measurement import room_dimensions_from_8_corners


def make_q(f=800.0, baseline_mm=120.0, cx=320.0, cy=240.0):
    # Rectified horizontal stereo Q matrix; positive disparity means x_left - x_right.
    return np.array([
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0, f],
        [0.0, 0.0, 1.0 / baseline_mm, 0.0],
    ])


def test_reproject_point_depth_from_known_disparity():
    q = make_q(f=800, baseline_mm=120)
    # Expected depth Z = f*B/d = 800*120/40 = 2400 mm.
    xyz = reproject_point(400, 250, 40, q)
    assert np.isclose(xyz[2], 2400.0)
    assert np.isclose(xyz[0], (400 - 320) * 2400 / 800)
    assert np.isclose(xyz[1], (250 - 240) * 2400 / 800)


def test_polygon_edge_lengths_closed_rectangle():
    points = np.array([[0, 0, 0], [100, 0, 0], [100, 50, 0], [0, 50, 0]], dtype=float)
    lengths = polygon_edge_lengths(points, closed=True)
    assert np.allclose(lengths, [100, 50, 100, 50])


def test_distance_3d():
    assert np.isclose(distance_3d(np.array([0, 0, 0]), np.array([3, 4, 12])), 13.0)


def test_room_dimensions_from_eight_corners():
    # A room 4 m wide, 5 m long, and 2.5 m high.
    floor = np.array([[0, 0, 0], [4000, 0, 0], [4000, 5000, 0], [0, 5000, 0]], dtype=float)
    ceiling = floor + np.array([0, 0, 2500])
    result = room_dimensions_from_8_corners(np.vstack([floor, ceiling]))
    assert np.isclose(result["width_mm"], 4000)
    assert np.isclose(result["length_mm"], 5000)
    assert np.isclose(result["height_mm"], 2500)
    assert np.isclose(result["volume_m3"], 50.0)


def test_room_dimensions_generic_units():
    from room_measurement import room_dimensions_from_8_corners_in_units

    floor = np.array([[0, 0, 0], [4, 0, 0], [4, 5, 0], [0, 5, 0]], dtype=float)
    ceiling = floor + np.array([0, 0, 2.5])
    result = room_dimensions_from_8_corners_in_units(np.vstack([floor, ceiling]))
    assert np.isclose(result["width"], 4.0)
    assert np.isclose(result["length"], 5.0)
    assert np.isclose(result["height"], 2.5)
    assert np.isclose(result["volume"], 50.0)
