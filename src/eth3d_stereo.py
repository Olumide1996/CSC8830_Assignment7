#!/usr/bin/env python3
"""Load and process the ETH3D sfm_lab_room_1 synchronized RGB stereo sequence.

ETH3D's extrinsics_1_2.txt maps points from camera 2 to camera 1. To use the
usual OpenCV convention (left-camera coordinates -> right-camera coordinates),
we therefore use camera 2 (rgb2) as the left camera and camera 1 (rgb) as right.

The two camera image streams have slightly different image sizes. Camera 1 is
center-cropped to camera 2's 741x460 size, and its principal point is adjusted
for that crop before stereo rectification.

The unit of the translation vector is inherited by all reconstructed 3-D
coordinates. The ETH3D SLAM format page describes the transform but does not
state its length unit explicitly. Do not label outputs as metres until that
unit has been independently confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Eth3DFrame:
    index: int
    timestamp: str
    left_rectified: np.ndarray
    right_rectified: np.ndarray


@dataclass
class Eth3DStereoSequence:
    root: Path
    timestamps: list[str]
    left_paths: list[Path]
    right_paths: list[Path]
    image_size: tuple[int, int]  # width, height
    K_left: np.ndarray
    K_right: np.ndarray
    R_left_to_right: np.ndarray
    T_left_to_right: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    left_map_x: np.ndarray
    left_map_y: np.ndarray
    right_map_x: np.ndarray
    right_map_y: np.ndarray

    @property
    def baseline_units(self) -> float:
        return float(np.linalg.norm(self.T_left_to_right))

    @property
    def frame_count(self) -> int:
        return len(self.timestamps)

    def _read_and_prepare_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= index < self.frame_count:
            raise IndexError(f"Frame index {index} is outside 0..{self.frame_count - 1}.")

        # Camera 2 is the left view; camera 1 is the right view.
        left = cv2.imread(str(self.left_paths[index]), cv2.IMREAD_COLOR)
        right = cv2.imread(str(self.right_paths[index]), cv2.IMREAD_COLOR)
        if left is None or right is None:
            raise ValueError(f"Could not read synchronized ETH3D frame {index}.")

        width, height = self.image_size
        if left.shape[1] != width or left.shape[0] != height:
            raise ValueError(
                f"Camera 2 frame has size {left.shape[1]}x{left.shape[0]}; "
                f"expected {width}x{height}."
            )

        # Crop the larger camera-1 image centrally to the common camera-2 size.
        h, w = right.shape[:2]
        if w < width or h < height:
            raise ValueError("Camera 1 frame is smaller than the common stereo image size.")
        x0 = (w - width) // 2
        y0 = (h - height) // 2
        right = right[y0:y0 + height, x0:x0 + width]
        return left, right

    def get_rectified_pair(self, index: int) -> Eth3DFrame:
        left, right = self._read_and_prepare_pair(index)
        left_rect = cv2.remap(
            left, self.left_map_x, self.left_map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        right_rect = cv2.remap(
            right, self.right_map_x, self.right_map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return Eth3DFrame(
            index=index,
            timestamp=self.timestamps[index],
            left_rectified=left_rect,
            right_rectified=right_rect,
        )


def _read_intrinsics(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.isfinite(values).all():
        raise ValueError(f"Expected fx fy cx cy in {path.name}.")
    fx, fy, cx, cy = values
    if fx <= 0 or fy <= 0:
        raise ValueError(f"Invalid focal length in {path.name}.")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def load_eth3d_sequence(dataset_root: str | Path) -> Eth3DStereoSequence:
    """Load ETH3D stereo calibration and prepare OpenCV rectification maps."""
    root = Path(dataset_root).expanduser().resolve()
    required = [
        root / "rgb", root / "rgb2", root / "calibration.txt",
        root / "calibration2.txt", root / "extrinsics_1_2.txt",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "ETH3D dataset is incomplete. Missing: " + ", ".join(missing)
        )

    camera1_paths = sorted((root / "rgb").glob("*.png"), key=lambda p: float(p.stem))
    camera2_paths = sorted((root / "rgb2").glob("*.png"), key=lambda p: float(p.stem))
    camera1_by_name = {p.name: p for p in camera1_paths}
    camera2_by_name = {p.name: p for p in camera2_paths}
    common_names = sorted(set(camera1_by_name) & set(camera2_by_name), key=lambda n: float(Path(n).stem))
    if not common_names:
        raise ValueError("No matching timestamped PNG frames were found in rgb/ and rgb2/.")

    # Camera 2 (rgb2) is the left image and camera 1 (rgb) is the right image.
    sample_left = cv2.imread(str(camera2_by_name[common_names[0]]), cv2.IMREAD_COLOR)
    sample_right = cv2.imread(str(camera1_by_name[common_names[0]]), cv2.IMREAD_COLOR)
    if sample_left is None or sample_right is None:
        raise ValueError("Could not read the first synchronized image pair.")
    height, width = sample_left.shape[:2]

    K_camera1 = _read_intrinsics(root / "calibration.txt")
    K_left = _read_intrinsics(root / "calibration2.txt")
    K_right = K_camera1.copy()

    # Camera 1 is centre-cropped to camera 2's image dimensions. Correct its
    # principal point for the crop (cx' = cx - x0, cy' = cy - y0).
    right_height, right_width = sample_right.shape[:2]
    if right_width < width or right_height < height:
        raise ValueError("Camera 1 image dimensions must be at least as large as camera 2.")
    crop_x = (right_width - width) // 2
    crop_y = (right_height - height) // 2
    K_right[0, 2] -= crop_x
    K_right[1, 2] -= crop_y

    transform = np.loadtxt(root / "extrinsics_1_2.txt", dtype=np.float64)
    if transform.shape != (3, 4) or not np.isfinite(transform).all():
        raise ValueError("extrinsics_1_2.txt must contain a finite 3x4 transform.")
    # ETH3D specifies this transform as camera 2 -> camera 1. Because we set
    # camera 2 as the left image and camera 1 as the right image, it is already
    # the left-to-right transform required by cv2.stereoRectify.
    R_left_to_right = transform[:, :3]
    T_left_to_right = transform[:, 3].reshape(3, 1)

    image_size = (int(width), int(height))
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K_left,
        np.zeros((5, 1), dtype=np.float64),
        K_right,
        np.zeros((5, 1), dtype=np.float64),
        image_size,
        R_left_to_right,
        T_left_to_right,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    left_map_x, left_map_y = cv2.initUndistortRectifyMap(
        K_left, np.zeros((5, 1), dtype=np.float64), R1, P1,
        image_size, cv2.CV_32FC1,
    )
    right_map_x, right_map_y = cv2.initUndistortRectifyMap(
        K_right, np.zeros((5, 1), dtype=np.float64), R2, P2,
        image_size, cv2.CV_32FC1,
    )

    return Eth3DStereoSequence(
        root=root,
        timestamps=[Path(name).stem for name in common_names],
        left_paths=[camera2_by_name[name] for name in common_names],
        right_paths=[camera1_by_name[name] for name in common_names],
        image_size=image_size,
        K_left=K_left,
        K_right=K_right,
        R_left_to_right=R_left_to_right,
        T_left_to_right=T_left_to_right,
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        left_map_x=left_map_x, left_map_y=left_map_y,
        right_map_x=right_map_x, right_map_y=right_map_y,
    )


def compute_eth3d_disparity(
    left_rectified: np.ndarray,
    right_rectified: np.ndarray,
    num_disparities: int = 128,
    block_size: int = 5,
) -> np.ndarray:
    """Compute positive left-view disparity using StereoSGBM."""
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError("Disparity range must be a positive multiple of 16.")
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("Block size must be an odd value of at least 3.")
    if left_rectified.shape[:2] != right_rectified.shape[:2]:
        raise ValueError("Rectified left and right images must have the same dimensions.")

    left_gray = cv2.cvtColor(left_rectified, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_rectified, cv2.COLOR_BGR2GRAY)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=int(num_disparities),
        blockSize=int(block_size),
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0


def depth_map_from_disparity(disparity: np.ndarray, Q: np.ndarray):
    """Return XYZ map and a valid positive-depth mask in calibration units."""
    xyz = cv2.reprojectImageTo3D(disparity.astype(np.float32), np.asarray(Q, dtype=np.float64))
    valid = (
        (disparity > 0.5)
        & np.isfinite(xyz).all(axis=2)
        & (xyz[:, :, 2] > 0)
    )
    return xyz, valid


def depth_preview(disparity: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Colorize relative depth for display; colors are not a metric legend."""
    xyz, valid = depth_map_from_disparity(disparity, Q)
    preview = np.zeros(disparity.shape, dtype=np.uint8)
    if np.any(valid):
        depth = xyz[:, :, 2]
        low, high = np.percentile(depth[valid], [5, 95])
        if high > low:
            preview[valid] = np.clip((depth[valid] - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)
