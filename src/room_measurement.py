#!/usr/bin/env python3
"""Room-dimension calculations for Assignment 7, Problem 3."""
from __future__ import annotations
import numpy as np
from stereo_geometry import distance_3d


def room_dimensions_from_8_corners_in_units(points_3d: np.ndarray) -> dict:
    """Estimate a rectangular room from 8 triangulated corners in any unit.

    Required point order:
      F1, F2, F3, F4 = floor corners clockwise when viewed from above
      C1, C2, C3, C4 = ceiling corners directly above F1, F2, F3, F4

    All lengths are returned in the same unit as the input 3-D coordinates.
    """
    p = np.asarray(points_3d, dtype=np.float64)
    if p.shape != (8, 3) or not np.isfinite(p).all():
        raise ValueError(
            "Exactly 8 finite 3-D points are required: 4 floor corners followed by "
            "the 4 corresponding ceiling corners."
        )
    floor = p[:4]
    ceiling = p[4:]
    width_a = distance_3d(floor[0], floor[1])
    width_b = distance_3d(floor[3], floor[2])
    length_a = distance_3d(floor[1], floor[2])
    length_b = distance_3d(floor[0], floor[3])
    heights = [distance_3d(floor[i], ceiling[i]) for i in range(4)]
    width = (width_a + width_b) / 2.0
    length = (length_a + length_b) / 2.0
    height = float(np.mean(heights))
    return {
        "width": width,
        "length": length,
        "height": height,
        "volume": width * length * height,
        "width_edge_estimates": [width_a, width_b],
        "length_edge_estimates": [length_a, length_b],
        "height_estimates": heights,
    }


def room_dimensions_from_8_corners(points_3d_mm: np.ndarray) -> dict:
    """Backward-compatible millimetre result used by the local-rig tab."""
    result = room_dimensions_from_8_corners_in_units(points_3d_mm)
    return {
        "width_mm": result["width"],
        "length_mm": result["length"],
        "height_mm": result["height"],
        "volume_m3": (result["width"] / 1000.0)
        * (result["length"] / 1000.0)
        * (result["height"] / 1000.0),
        "width_edge_estimates_mm": result["width_edge_estimates"],
        "length_edge_estimates_mm": result["length_edge_estimates"],
        "height_estimates_mm": result["height_estimates"],
    }
