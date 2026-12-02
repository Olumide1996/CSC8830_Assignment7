"""
CSC 8830 - Assignment 6
Four-View Planar SFM Camera Pose Reconstruction

This script builds on the previously estimated planar homographies.

It:
1. Loads the four SFM images.
2. Loads the calibrated camera matrix and distortion coefficients.
3. Loads the manually verified A4 corners from View 1.
4. Loads the three previously estimated pairwise homographies.
5. Propagates the four physical A4 corners through all four views.
6. Assigns metric planar coordinates to the A4 sheet:
       width  = 210 mm
       height = 297 mm
7. Estimates camera pose for each view using solvePnP.
8. Computes camera centers using:
       C = -R^T t
9. Computes reprojection errors.
10. Saves camera parameters, poses, positions, corner coordinates,
    and visualizations for the SFM report.

Coordinate convention for the A4 plane:

    TL = (0,   0,   0) mm
    TR = (210, 0,   0) mm
    BR = (210, 297, 0) mm
    BL = (0,   297, 0) mm

View 1 is used as the reference image.
"""


from pathlib import Path
import json

import cv2
import numpy as np


# =====================================================================
# PROJECT PATHS
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "sfm"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "sfm"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# INPUT FILES
# =====================================================================

IMAGE_FILES = [
    DATA_DIR / "view1.jpeg",
    DATA_DIR / "view2.jpeg",
    DATA_DIR / "view3.jpeg",
    DATA_DIR / "view4.jpeg",
]

CALIBRATION_FILE = (
    DATA_DIR
    / "camera_calibration.npz"
)

CORNERS_FILE = (
    OUTPUT_DIR
    / "a4_boundary_corners.json"
)


# =====================================================================
# A4 PHYSICAL DIMENSIONS
# =====================================================================

A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


# =====================================================================
# A4 OBJECT-SPACE POINTS
# =====================================================================

OBJECT_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],                       # Top-left
        [A4_WIDTH_MM, 0.0, 0.0],               # Top-right
        [A4_WIDTH_MM, A4_HEIGHT_MM, 0.0],      # Bottom-right
        [0.0, A4_HEIGHT_MM, 0.0],              # Bottom-left
    ],
    dtype=np.float32
)


CORNER_NAMES = [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
]


# =====================================================================
# HOMOGRAPHY FILES
# =====================================================================

HOMOGRAPHY_FILES = [
    OUTPUT_DIR / "homography_view1_to_view2.json",
    OUTPUT_DIR / "homography_view2_to_view3.json",
    OUTPUT_DIR / "homography_view3_to_view4.json",
]


# =====================================================================
# LOAD CALIBRATION
# =====================================================================

def load_calibration():
    """Load the previously calculated camera calibration."""

    if not CALIBRATION_FILE.exists():

        raise FileNotFoundError(
            f"Calibration file not found:\n"
            f"{CALIBRATION_FILE}"
        )

    calibration = np.load(
        CALIBRATION_FILE
    )

    camera_matrix = (
        calibration["camera_matrix"]
        .astype(np.float64)
    )

    dist_coeffs = (
        calibration["dist_coeffs"]
        .astype(np.float64)
    )

    image_size = (
        calibration["image_size"]
        .astype(int)
    )

    return (
        camera_matrix,
        dist_coeffs,
        image_size
    )


# =====================================================================
# LOAD IMAGES
# =====================================================================

def load_images():
    """Load the four SFM images."""

    images = []

    for path in IMAGE_FILES:

        if not path.exists():

            raise FileNotFoundError(
                f"Image not found:\n{path}"
            )

        image = cv2.imread(
            str(path)
        )

        if image is None:

            raise RuntimeError(
                f"OpenCV could not read:\n{path}"
            )

        images.append(image)

    return images


# =====================================================================
# LOAD MANUAL CORNERS
# =====================================================================

def load_reference_corners():
    """
    Load the four manually verified physical A4 corners
    from View 1.
    """

    if not CORNERS_FILE.exists():

        raise FileNotFoundError(
            f"A4 corner file not found:\n"
            f"{CORNERS_FILE}\n\n"
            f"Run select_a4_corners.py first."
        )

    with open(
        CORNERS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    corners_data = data["corners"]

    points = np.array(
        [
            corners_data["top_left"],
            corners_data["top_right"],
            corners_data["bottom_right"],
            corners_data["bottom_left"],
        ],
        dtype=np.float32
    )

    return points


# =====================================================================
# LOAD HOMOGRAPHY
# =====================================================================

def load_homography(path):
    """Load a saved 3x3 homography."""

    if not path.exists():

        raise FileNotFoundError(
            f"Homography file not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    H = np.array(
        data["homography"],
        dtype=np.float64
    )

    if H.shape != (3, 3):

        raise ValueError(
            f"Invalid homography shape in {path}: "
            f"{H.shape}"
        )

    return H


# =====================================================================
# TRANSFORM IMAGE POINTS
# =====================================================================

def transform_points(
    H,
    points
):
    """Apply a homography to 2D points."""

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(
        points,
        H.astype(np.float64)
    )

    return transformed.reshape(-1, 2)


# =====================================================================
# CAMERA POSE
# =====================================================================

def estimate_pose(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs
):
    """
    Estimate camera pose from four coplanar A4 corners.

    SOLVEPNP_IPPE is specifically designed for planar points.
    """

    object_points = np.asarray(
        object_points,
        dtype=np.float32
    )

    image_points = np.asarray(
        image_points,
        dtype=np.float32
    )

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE
    )

    if not success:

        raise RuntimeError(
            "solvePnP failed to estimate camera pose."
        )

    rotation_matrix, _ = cv2.Rodrigues(
        rvec
    )

    return (
        rotation_matrix,
        rvec,
        tvec
    )


# =====================================================================
# CAMERA CENTER
# =====================================================================

def calculate_camera_center(
    rotation_matrix,
    translation_vector
):
    """
    Convert world-to-camera pose into camera center.

    Camera model:

        X_camera = R X_world + t

    Therefore:

        C = -R^T t
    """

    camera_center = (
        -rotation_matrix.T
        @
        translation_vector.reshape(3, 1)
    )

    return camera_center.reshape(3)


# =====================================================================
# REPROJECTION
# =====================================================================

def calculate_reprojection(
    object_points,
    rotation_vector,
    translation_vector,
    camera_matrix,
    dist_coeffs
):
    """Project A4 corners back into the image."""

    projected, _ = cv2.projectPoints(
        object_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        dist_coeffs
    )

    return projected.reshape(-1, 2)


def calculate_errors(
    observed_points,
    projected_points
):
    """Calculate per-point and mean reprojection error."""

    errors = np.linalg.norm(
        observed_points
        -
        projected_points,
        axis=1
    )

    return (
        errors,
        float(np.mean(errors))
    )


# =====================================================================
# DRAW VIEW BOUNDARY
# =====================================================================

def draw_view_boundary(
    image,
    corners,
    view_number,
    output_path
):
    """Draw the propagated A4 boundary on a view."""

    result = image.copy()

    corners_int = np.round(
        corners
    ).astype(np.int32)

    # Draw polygon.
    cv2.polylines(
        result,
        [corners_int],
        True,
        (0, 255, 0),
        5
    )

    labels = [
        "TL",
        "TR",
        "BR",
        "BL"
    ]

    for point, label in zip(
        corners_int,
        labels
    ):

        x, y = point

        cv2.circle(
            result,
            (int(x), int(y)),
            9,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            result,
            label,
            (
                int(x) + 10,
                int(y) - 10
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        result,
        (
            f"View {view_number} - "
            f"Propagated A4 Planar Boundary"
        ),
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.imwrite(
        str(output_path),
        result
    )


# =====================================================================
# CAMERA POSE VISUALIZATION
# =====================================================================

def create_camera_position_plot(
    camera_centers,
    output_path
):
    """
    Create a 3D visualization of camera centers.

    Matplotlib is imported here so the main SFM calculation
    does not depend on it until this visualization is created.
    """

    import matplotlib.pyplot as plt

    centers = np.asarray(
        camera_centers,
        dtype=np.float64
    )

    figure = plt.figure(
        figsize=(9, 7)
    )

    axis = figure.add_subplot(
        111,
        projection="3d"
    )

    # Camera positions.
    axis.scatter(
        centers[:, 0],
        centers[:, 1],
        centers[:, 2],
        s=80
    )

    # Label each camera.
    for index, center in enumerate(
        centers,
        start=1
    ):

        axis.text(
            center[0],
            center[1],
            center[2],
            f"Camera {index}"
        )

    # Draw the A4 plane in world coordinates.
    plane = np.array(
        [
            [0, 0, 0],
            [A4_WIDTH_MM, 0, 0],
            [A4_WIDTH_MM, A4_HEIGHT_MM, 0],
            [0, A4_HEIGHT_MM, 0],
            [0, 0, 0],
        ],
        dtype=np.float64
    )

    axis.plot(
        plane[:, 0],
        plane[:, 1],
        plane[:, 2],
        linewidth=2
    )

    axis.set_xlabel(
        "X (mm)"
    )

    axis.set_ylabel(
        "Y (mm)"
    )

    axis.set_zlabel(
        "Z (mm)"
    )

    axis.set_title(
        "Four-View SFM Camera Positions and A4 Plane"
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=200
    )

    plt.close(
        figure
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print(
        "CSC 8830 - FOUR-VIEW SFM CAMERA POSE RECONSTRUCTION"
    )
    print("=" * 70)

    # -----------------------------------------------------------------
    # 1. LOAD CALIBRATION
    # -----------------------------------------------------------------

    print(
        "\n[1/6] Loading camera calibration..."
    )

    (
        camera_matrix,
        dist_coeffs,
        image_size
    ) = load_calibration()

    print(
        "\nCamera matrix:"
    )

    print(
        camera_matrix
    )

    print(
        "\nDistortion coefficients:"
    )

    print(
        dist_coeffs
    )

    print(
        "\nCalibration image size:",
        image_size.tolist()
    )

    # -----------------------------------------------------------------
    # 2. LOAD IMAGES AND CORNERS
    # -----------------------------------------------------------------

    print(
        "\n[2/6] Loading images and verified A4 corners..."
    )

    images = load_images()

    reference_corners = (
        load_reference_corners()
    )

    print(
        "\nView 1 reference corners:"
    )

    for name, point in zip(
        CORNER_NAMES,
        reference_corners
    ):

        print(
            f"{name}: "
            f"x={point[0]:.2f}, "
            f"y={point[1]:.2f}"
        )

    # -----------------------------------------------------------------
    # 3. LOAD HOMOGRAPHIES
    # -----------------------------------------------------------------

    print(
        "\n[3/6] Loading pairwise homographies..."
    )

    H12 = load_homography(
        HOMOGRAPHY_FILES[0]
    )

    H23 = load_homography(
        HOMOGRAPHY_FILES[1]
    )

    H34 = load_homography(
        HOMOGRAPHY_FILES[2]
    )

    # Chain transformations.
    #
    # View 1 -> View 2:
    #
    #       H12
    #
    # View 1 -> View 3:
    #
    #       H23 H12
    #
    # View 1 -> View 4:
    #
    #       H34 H23 H12

    H13 = H23 @ H12
    H14 = H34 @ H23 @ H12

    # -----------------------------------------------------------------
    # 4. PROPAGATE FOUR PHYSICAL CORNERS
    # -----------------------------------------------------------------

    print(
        "\n[4/6] Propagating A4 corners through all four views..."
    )

    corners_by_view = []

    # View 1.
    corners_view1 = (
        reference_corners.copy()
    )

    # View 2.
    corners_view2 = transform_points(
        H12,
        reference_corners
    )

    # View 3.
    corners_view3 = transform_points(
        H13,
        reference_corners
    )

    # View 4.
    corners_view4 = transform_points(
        H14,
        reference_corners
    )

    corners_by_view = [
        corners_view1,
        corners_view2,
        corners_view3,
        corners_view4,
    ]

    # Save visualization for every view.
    for index, corners in enumerate(
        corners_by_view,
        start=1
    ):

        output_path = (
            OUTPUT_DIR
            /
            f"sfm_a4_boundary_view{index}.jpg"
        )

        draw_view_boundary(
            images[index - 1],
            corners,
            index,
            output_path
        )

        print(
            f"\nView {index} propagated corners:"
        )

        for name, point in zip(
            CORNER_NAMES,
            corners
        ):

            print(
                f"  {name}: "
                f"x={point[0]:.2f}, "
                f"y={point[1]:.2f}"
            )

    # -----------------------------------------------------------------
    # 5. CAMERA POSES
    # -----------------------------------------------------------------

    print(
        "\n[5/6] Estimating camera poses..."
    )

    camera_results = []

    for index, image_points in enumerate(
        corners_by_view,
        start=1
    ):

        (
            rotation_matrix,
            rvec,
            tvec
        ) = estimate_pose(
            OBJECT_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs
        )

        camera_center = (
            calculate_camera_center(
                rotation_matrix,
                tvec
            )
        )

        projected_points = (
            calculate_reprojection(
                OBJECT_POINTS,
                rvec,
                tvec,
                camera_matrix,
                dist_coeffs
            )
        )

        (
            point_errors,
            mean_error
        ) = calculate_errors(
            image_points,
            projected_points
        )

        print(
            f"\nView {index}"
        )

        print(
            "Rotation matrix:"
        )

        print(
            rotation_matrix
        )

        print(
            "Translation vector (mm):"
        )

        print(
            tvec.reshape(3)
        )

        print(
            "Camera center (mm):"
        )

        print(
            camera_center
        )

        print(
            "Mean reprojection error (pixels): "
            f"{mean_error:.4f}"
        )

        print(
            "Maximum reprojection error (pixels): "
            f"{np.max(point_errors):.4f}"
        )

        camera_results.append(
            {
                "view": index,

                "image_points": [
                    [
                        float(point[0]),
                        float(point[1])
                    ]
                    for point in image_points
                ],

                "object_points_mm": [
                    [
                        float(point[0]),
                        float(point[1]),
                        float(point[2])
                    ]
                    for point in OBJECT_POINTS
                ],

                "rotation_matrix":
                    rotation_matrix.tolist(),

                "rotation_vector":
                    rvec.reshape(3).tolist(),

                "translation_vector_mm":
                    tvec.reshape(3).tolist(),

                "camera_center_mm":
                    camera_center.tolist(),

                "projected_points": [
                    [
                        float(point[0]),
                        float(point[1])
                    ]
                    for point in projected_points
                ],

                "point_reprojection_errors_pixels":
                    point_errors.tolist(),

                "mean_reprojection_error_pixels":
                    mean_error,

                "max_reprojection_error_pixels":
                    float(np.max(point_errors)),
            }
        )

    # -----------------------------------------------------------------
    # 6. SAVE RESULTS
    # -----------------------------------------------------------------

    print(
        "\n[6/6] Saving SFM camera results..."
    )

    # ---------------------------------------------------------------
    # JSON
    # ---------------------------------------------------------------

    results = {
        "description":
            "Four-view planar SFM camera pose reconstruction",

        "object":
            "A4 planar sheet",

        "a4_dimensions_mm": {
            "width": A4_WIDTH_MM,
            "height": A4_HEIGHT_MM,
        },

        "camera_matrix":
            camera_matrix.tolist(),

        "distortion_coefficients":
            dist_coeffs.tolist(),

        "calibration_image_size":
            image_size.tolist(),

        "homography_chain":
            {
                "H12":
                    H12.tolist(),
                "H23":
                    H23.tolist(),
                "H34":
                    H34.tolist(),
                "H13":
                    H13.tolist(),
                "H14":
                    H14.tolist(),
            },

        "views":
            camera_results,
    }

    json_output = (
        OUTPUT_DIR
        /
        "sfm_camera_poses.json"
    )

    with open(
        json_output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ---------------------------------------------------------------
    # CSV camera positions
    # ---------------------------------------------------------------

    csv_output = (
        OUTPUT_DIR
        /
        "camera_positions.csv"
    )

    with open(
        csv_output,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "view,x_mm,y_mm,z_mm,"
            "mean_reprojection_error_px,"
            "max_reprojection_error_px\n"
        )

        for result in camera_results:

            center = result[
                "camera_center_mm"
            ]

            file.write(
                f"{result['view']},"
                f"{center[0]:.6f},"
                f"{center[1]:.6f},"
                f"{center[2]:.6f},"
                f"{result['mean_reprojection_error_pixels']:.6f},"
                f"{result['max_reprojection_error_pixels']:.6f}\n"
            )

    # ---------------------------------------------------------------
    # Camera-position plot
    # ---------------------------------------------------------------

    camera_centers = np.array(
        [
            result["camera_center_mm"]
            for result in camera_results
        ],
        dtype=np.float64
    )

    plot_output = (
        OUTPUT_DIR
        /
        "camera_positions_3d.png"
    )

    create_camera_position_plot(
        camera_centers,
        plot_output
    )

    # ---------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "FOUR-VIEW SFM POSE RECONSTRUCTION COMPLETE"
    )

    print(
        "=" * 70
    )

    for result in camera_results:

        center = result[
            "camera_center_mm"
        ]

        print(
            f"View {result['view']}: "
            f"Camera center = "
            f"("
            f"{center[0]:.2f}, "
            f"{center[1]:.2f}, "
            f"{center[2]:.2f}"
            f") mm | "
            f"mean error = "
            f"{result['mean_reprojection_error_pixels']:.4f} px"
        )

    print(
        "\nCamera pose JSON:"
    )

    print(
        json_output
    )

    print(
        "\nCamera positions CSV:"
    )

    print(
        csv_output
    )

    print(
        "\n3D camera-position plot:"
    )

    print(
        plot_output
    )

    print(
        "\nPer-view boundary visualizations:"
    )

    for index in range(1, 5):

        print(
            OUTPUT_DIR
            /
            f"sfm_a4_boundary_view{index}.jpg"
        )

    print(
        "=" * 70
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()