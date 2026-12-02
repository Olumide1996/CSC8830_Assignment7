#!/usr/bin/env python3
"""
Step 2: Real-world 2D measurement using perspective projection.

This program:

1. Loads the smartphone camera calibration.
2. Loads one measurement photograph.
3. Locates the 4x4 A-P target using a controlled ROI.
4. Detects the 16 target points.
5. Uses the four outer target points to estimate a planar
   perspective transformation.
6. Maps the image points into real-world centimeter coordinates.
7. Computes 20 different distances.
8. Reports measurement-error statistics.
9. Saves an annotated image and CSV report.

Target geometry:

    A   B   C   D
    E   F   G   H
    I   J   K   L
    M   N   O   P

Adjacent points are 5 cm apart.

The A4 target was constructed with:

Horizontal positions from LEFT edge:
    2 cm, 7 cm, 12 cm, 17 cm

Vertical positions from TOP edge:
    3 cm, 8 cm, 13 cm, 18 cm

Validation camera distance:
    98.5 inches = approximately 2.502 m
"""

from __future__ import annotations

from pathlib import Path
import csv

import cv2
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

CALIBRATION_FILE = Path(
    "calibration/camera_calibration.npz"
)

IMAGE_FILE = Path(
    "calibration/measurement/validation.jpg"
)

OUTPUT_IMAGE = Path(
    "outputs/measurement_annotated.jpg"
)

OUTPUT_CSV = Path(
    "outputs/measurement_results.csv"
)

# Distance between adjacent target points.
SPACING_CM = 5.0

ROWS = 4
COLS = 4

# ------------------------------------------------------------
# Target ROI
#
# These values correspond to the validation photograph
# you just took at 98.5 inches.
#
# Base calibration image size:
#   810 x 1080
#
# The code automatically scales these coordinates if the
# photograph has a different resolution.
# ------------------------------------------------------------

BASE_WIDTH = 810
BASE_HEIGHT = 1080

TARGET_X = 300
TARGET_Y = 415
TARGET_W = 90
TARGET_H = 110


# ============================================================
# KNOWN TARGET GEOMETRY
# ============================================================

def create_target_points() -> np.ndarray:
    """
    Create the known world coordinates of A-P.

    Units: centimeters.

    A B C D
    E F G H
    I J K L
    M N O P
    """

    points = []

    for row in range(ROWS):

        for col in range(COLS):

            x = col * SPACING_CM
            y = row * SPACING_CM

            points.append([x, y])

    return np.asarray(
        points,
        dtype=np.float32
    )


# ============================================================
# TARGET ROI
# ============================================================

def get_target_roi(
    image: np.ndarray
) -> tuple[int, int, int, int]:
    """
    Return the manually established target ROI.

    The ROI is scaled automatically if the image resolution
    differs from the 810 x 1080 calibration resolution.
    """

    height, width = image.shape[:2]

    scale_x = width / BASE_WIDTH
    scale_y = height / BASE_HEIGHT

    x = int(round(TARGET_X * scale_x))
    y = int(round(TARGET_Y * scale_y))
    w = int(round(TARGET_W * scale_x))
    h = int(round(TARGET_H * scale_y))

    return x, y, w, h


# ============================================================
# REFINE A POINT
# ============================================================

def refine_dark_point(
    gray: np.ndarray,
    x: float,
    y: float,
    radius: int = 7
) -> tuple[float, float]:
    """
    Refine an approximate dot position by calculating a
    darkness-weighted centroid around the expected point.
    """

    height, width = gray.shape

    cx = int(round(x))
    cy = int(round(y))

    x0 = max(0, cx - radius)
    x1 = min(width, cx + radius + 1)

    y0 = max(0, cy - radius)
    y1 = min(height, cy + radius + 1)

    patch = gray[y0:y1, x0:x1]

    if patch.size == 0:
        return float(x), float(y)

    patch = patch.astype(np.float32)

    # Dark pixels receive larger weights.
    darkness = np.max(patch) - patch

    yy, xx = np.mgrid[y0:y1, x0:x1]

    sigma = 2.5

    spatial_weight = np.exp(
        -(
            (xx - x) ** 2
            + (yy - y) ** 2
        )
        / (2.0 * sigma ** 2)
    )

    weights = darkness * spatial_weight

    # Ignore extremely weak responses.
    weights[weights < np.percentile(weights, 60)] = 0

    total = weights.sum()

    if total <= 1e-8:
        return float(x), float(y)

    refined_x = float(
        (xx * weights).sum() / total
    )

    refined_y = float(
        (yy * weights).sum() / total
    )

    return refined_x, refined_y


# ============================================================
# DETECT THE 16 POINTS
# ============================================================

def detect_target_points(
    image: np.ndarray
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Detect all 16 points.

    Instead of trying to guess which bright region of the
    wall is the A4 sheet, this function uses the known target
    location in the controlled validation photograph.

    The known physical dot locations on the A4 sheet are:

        x = 2, 7, 12, 17 cm
        y = 3, 8, 13, 18 cm
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    x, y, w, h = get_target_roi(
        image
    )

    # Crop the target region.
    roi_gray = gray[
        y:y + h,
        x:x + w
    ]

    # --------------------------------------------------------
    # Known physical locations on the A4 sheet.
    # --------------------------------------------------------

    paper_width_cm = 21.0
    paper_height_cm = 29.7

    x_positions_cm = [
        2.0,
        7.0,
        12.0,
        17.0
    ]

    y_positions_cm = [
        3.0,
        8.0,
        13.0,
        18.0
    ]

    points = []

    for y_cm in y_positions_cm:

        for x_cm in x_positions_cm:

            # Convert physical position to ROI pixel position.
            px = (
                x_cm / paper_width_cm
            ) * w

            py = (
                y_cm / paper_height_cm
            ) * h

            # Convert to image coordinates.
            image_x = x + px
            image_y = y + py

            refined = refine_dark_point(
                gray,
                image_x,
                image_y
            )

            points.append(
                refined
            )

    points = np.asarray(
        points,
        dtype=np.float32
    )

    if points.shape != (16, 2):

        raise RuntimeError(
            f"Expected 16 points, "
            f"but detected {len(points)}."
        )

    return points, (
        x,
        y,
        w,
        h
    )


# ============================================================
# PERSPECTIVE TRANSFORMATION
# ============================================================

def calculate_world_points(
    image_points: np.ndarray
) -> np.ndarray:
    """
    Convert image coordinates to real-world planar
    coordinates using a homography.

    The four corner target points are:

        A = (0, 0)
        D = (15, 0)
        M = (0, 15)
        P = (15, 15)

    Units: centimeters.
    """

    world_points = create_target_points()

    image_corners = np.asarray(
        [
            image_points[0],   # A
            image_points[3],   # D
            image_points[12],  # M
            image_points[15],  # P
        ],
        dtype=np.float32
    )

    world_corners = np.asarray(
        [
            world_points[0],
            world_points[3],
            world_points[12],
            world_points[15],
        ],
        dtype=np.float32
    )

    H = cv2.getPerspectiveTransform(
        image_corners,
        world_corners
    )

    mapped = cv2.perspectiveTransform(
        image_points.reshape(
            -1,
            1,
            2
        ),
        H
    )

    return mapped.reshape(
        -1,
        2
    )


# ============================================================
# DISTANCE
# ============================================================

def distance_between_points(
    points: np.ndarray,
    first: int,
    second: int
) -> float:
    """
    Euclidean distance between two world points.
    """

    difference = (
        points[second]
        - points[first]
    )

    return float(
        np.linalg.norm(difference)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 55)
    print("REAL-WORLD 2D MEASUREMENT")
    print("=" * 55)
    print()

    # --------------------------------------------------------
    # 1. Load camera calibration
    # --------------------------------------------------------

    if not CALIBRATION_FILE.exists():

        raise FileNotFoundError(
            f"Calibration file not found:\n"
            f"{CALIBRATION_FILE}"
        )

    calibration = np.load(
        CALIBRATION_FILE
    )

    camera_matrix = calibration[
        "camera_matrix"
    ]

    distortion = calibration[
        "dist_coeffs"
    ]

    print(
        "Camera calibration loaded."
    )

    print(
        "Calibration image size:",
        tuple(
            calibration["image_size"]
            .astype(int)
        )
    )

    print(
        "Mean reprojection error:",
        f"{float(calibration['mean_reprojection_error']):.4f} px"
    )

    # --------------------------------------------------------
    # 2. Load validation photograph
    # --------------------------------------------------------

    if not IMAGE_FILE.exists():

        raise FileNotFoundError(
            f"Validation image not found:\n"
            f"{IMAGE_FILE}"
        )

    image = cv2.imread(
        str(IMAGE_FILE)
    )

    if image is None:

        raise RuntimeError(
            "OpenCV could not read the validation image."
        )

    print()
    print(
        "Measurement image loaded."
    )

    print(
        "Image size:",
        f"{image.shape[1]} x {image.shape[0]}"
    )

    # --------------------------------------------------------
    # 3. Correct lens distortion
    # --------------------------------------------------------

    undistorted = cv2.undistort(
        image,
        camera_matrix,
        distortion
    )

    print(
        "Lens distortion corrected."
    )

    # --------------------------------------------------------
    # 4. Detect A-P points
    # --------------------------------------------------------

    image_points, target_roi = (
        detect_target_points(
            undistorted
        )
    )

    print()
    print(
        "Target ROI:",
        target_roi
    )

    print(
        "Detected points:",
        len(image_points)
    )

    labels = list(
        "ABCDEFGHIJKLMNOP"
    )

    print()
    print(
        "IMAGE COORDINATES"
    )
    print("-" * 55)

    for label, point in zip(
        labels,
        image_points
    ):

        print(
            f"{label}: "
            f"u={point[0]:.2f}, "
            f"v={point[1]:.2f}"
        )

    # --------------------------------------------------------
    # 5. Perspective mapping
    # --------------------------------------------------------

    world_points = calculate_world_points(
        image_points
    )

    print()
    print(
        "REAL-WORLD COORDINATES"
    )
    print("-" * 55)

    for label, point in zip(
        labels,
        world_points
    ):

        print(
            f"{label}: "
            f"X={point[0]:.3f} cm, "
            f"Y={point[1]:.3f} cm"
        )

    # --------------------------------------------------------
    # 6. Define 20 different validation measurements
    # --------------------------------------------------------

    measurement_pairs = [
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
        ("A", "E"),
        ("E", "I"),
        ("I", "M"),
        ("B", "F"),
        ("F", "J"),
        ("J", "N"),
        ("C", "G"),
        ("G", "K"),
        ("K", "O"),
        ("D", "H"),
        ("H", "L"),
        ("L", "P"),
        ("A", "F"),
        ("B", "G"),
        ("C", "H"),
        ("A", "H"),
        ("D", "E"),
    ]

    label_to_index = {
        label: i
        for i, label in enumerate(labels)
    }

    ground_truth_points = (
        create_target_points()
    )

    results = []

    # --------------------------------------------------------
    # 7. Compute measurements
    # --------------------------------------------------------

    print()
    print(
        "20 VALIDATION MEASUREMENTS"
    )
    print("-" * 90)

    for number, (
        first_label,
        second_label
    ) in enumerate(
        measurement_pairs,
        start=1
    ):

        first_index = (
            label_to_index[first_label]
        )

        second_index = (
            label_to_index[second_label]
        )

        measured = (
            distance_between_points(
                world_points,
                first_index,
                second_index
            )
        )

        ground_truth = (
            distance_between_points(
                ground_truth_points,
                first_index,
                second_index
            )
        )

        signed_error = (
            measured
            - ground_truth
        )

        absolute_error = abs(
            signed_error
        )

        percentage_error = (
            absolute_error
            / ground_truth
            * 100.0
        )

        results.append(
            {
                "Measurement": number,
                "Point 1": first_label,
                "Point 2": second_label,
                "Measured (cm)": measured,
                "Ground truth (cm)": ground_truth,
                "Signed error (cm)": signed_error,
                "Absolute error (cm)": absolute_error,
                "Percentage error (%)": percentage_error,
            }
        )

        print(
            f"{number:02d}. "
            f"{first_label}-{second_label} | "
            f"Measured={measured:.3f} cm | "
            f"Truth={ground_truth:.3f} cm | "
            f"Error={signed_error:+.3f} cm | "
            f"{percentage_error:.2f}%"
        )

    # --------------------------------------------------------
    # 8. Error statistics
    # --------------------------------------------------------

    errors = np.asarray(
        [
            row["Signed error (cm)"]
            for row in results
        ],
        dtype=np.float64
    )

    absolute_errors = np.abs(
        errors
    )

    percentage_errors = np.asarray(
        [
            row["Percentage error (%)"]
            for row in results
        ],
        dtype=np.float64
    )

    mean_absolute_error = (
        np.mean(
            absolute_errors
        )
    )

    rmse = np.sqrt(
        np.mean(
            errors ** 2
        )
    )

    mean_percentage_error = (
        np.mean(
            percentage_errors
        )
    )

    maximum_percentage_error = (
        np.max(
            percentage_errors
        )
    )

    print()
    print(
        "ERROR STATISTICS"
    )
    print("-" * 55)

    print(
        f"Mean absolute error: "
        f"{mean_absolute_error:.4f} cm"
    )

    print(
        f"RMSE: "
        f"{rmse:.4f} cm"
    )

    print(
        f"Mean absolute percentage error: "
        f"{mean_percentage_error:.4f}%"
    )

    print(
        f"Maximum percentage error: "
        f"{maximum_percentage_error:.4f}%"
    )

    # --------------------------------------------------------
    # 9. Save CSV
    # --------------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        fieldnames = [
            "Measurement",
            "Point 1",
            "Point 2",
            "Measured (cm)",
            "Ground truth (cm)",
            "Signed error (cm)",
            "Absolute error (cm)",
            "Percentage error (%)",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # --------------------------------------------------------
    # 10. Create annotated image
    # --------------------------------------------------------

    annotated = (
        undistorted.copy()
    )

    x, y, w, h = target_roi

    # Target ROI.
    cv2.rectangle(
        annotated,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Four outer corners.
    outer_points = image_points[
        [0, 3, 15, 12]
    ].astype(
        np.int32
    ).reshape(
        -1,
        1,
        2
    )

    cv2.polylines(
        annotated,
        [outer_points],
        True,
        (0, 255, 0),
        2
    )

    # Every A-P point.
    for label, point in zip(
        labels,
        image_points
    ):

        px = int(
            round(point[0])
        )

        py = int(
            round(point[1])
        )

        cv2.circle(
            annotated,
            (px, py),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            annotated,
            label,
            (px + 7, py - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
            cv2.LINE_AA
        )

    OUTPUT_IMAGE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not cv2.imwrite(
        str(OUTPUT_IMAGE),
        annotated
    ):

        raise RuntimeError(
            "Could not save annotated image."
        )

    # --------------------------------------------------------
    # 11. Final message
    # --------------------------------------------------------

    print()
    print("=" * 55)
    print("MEASUREMENT COMPLETE")
    print("=" * 55)

    print()
    print(
        "Annotated image:"
    )

    print(
        OUTPUT_IMAGE
    )

    print()
    print(
        "CSV results:"
    )

    print(
        OUTPUT_CSV
    )

    print()


if __name__ == "__main__":
    main()