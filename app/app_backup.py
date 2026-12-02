#!/usr/bin/env python3
"""CSC 8830 Assignment 7 web application.

Problem 1: estimate dimensions of an object using calibrated stereo.
Problem 3: estimate room width, length, and height from paired stereo videos.

Run from the project root:
    streamlit run app/app.py

The app requires a stereo_calibration.npz produced by src/calibrate_stereo.py.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from stereo_geometry import (  # noqa: E402
    compute_disparity,
    disparity_preview,
    load_stereo_calibration,
    polygon_edge_lengths,
    rectify_pair,
    triangulate_clicked_points,
)
from room_measurement import (  # noqa: E402
    room_dimensions_from_8_corners,
    room_dimensions_from_8_corners_in_units,
)
from eth3d_stereo import (  # noqa: E402
    load_eth3d_sequence,
    compute_eth3d_disparity,
    depth_map_from_disparity,
    depth_preview as eth3d_depth_preview,
)

st.set_page_config(page_title="CSC 8830 | Assignment 7", page_icon="📐", layout="wide")


def decode_image(uploaded_file):
    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {uploaded_file.name}")
    return image


def save_upload_to_temp(uploaded_file, suffix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(uploaded_file.getvalue())
        return tmp.name
    finally:
        tmp.close()


def get_video_metadata(uploaded_file):
    temp_path = save_upload_to_temp(uploaded_file, Path(uploaded_file.name).suffix or ".mp4")
    cap = cv2.VideoCapture(temp_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video: {uploaded_file.name}")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"frames": count, "fps": fps, "width": width, "height": height}
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)


def extract_video_frame(uploaded_file, frame_index: int):
    temp_path = save_upload_to_temp(uploaded_file, Path(uploaded_file.name).suffix or ".mp4")
    cap = cv2.VideoCapture(temp_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video: {uploaded_file.name}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read frame {frame_index} from {uploaded_file.name}")
        return frame
    finally:
        cap.release()
        Path(temp_path).unlink(missing_ok=True)


def draw_points(image_bgr, key: str, instruction: str):
    """Let the user click ordered landmarks on a resized image."""
    st.caption(instruction)
    try:
        from streamlit_drawable_canvas import st_canvas
    except ImportError:
        st.error("The point-selection component is missing. Install requirements.txt and rerun the app.")
        coords = st.text_area(
            "Fallback: enter one x,y coordinate per line in ORIGINAL image pixels, in the order described above.",
            key=f"{key}_manual_coords",
            height=120,
            placeholder="120, 250\n450, 250\n450, 600\n120, 600",
        )
        points = []
        for line in coords.splitlines():
            if not line.strip():
                continue
            try:
                x, y = [float(v.strip()) for v in line.split(",", maxsplit=1)]
                points.append((x, y))
            except Exception:
                st.warning(f"Could not parse coordinate line: {line}")
        return points, None

    h, w = image_bgr.shape[:2]
    scale = min(900.0 / w, 720.0 / h, 1.0)
    canvas_w = max(1, int(round(w * scale)))
    canvas_h = max(1, int(round(h * scale)))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb).resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)

    reset_col, count_col = st.columns([1, 3])
    reset_key = f"{key}_reset_version"
    if reset_key not in st.session_state:
        st.session_state[reset_key] = 0
    with reset_col:
        if st.button("Reset selected points", key=f"{key}_reset_button"):
            st.session_state[reset_key] += 1
    with count_col:
        st.caption("Click the required points in the specified order. Each click adds a point marker.")

    canvas = st_canvas(
        fill_color="rgba(0, 160, 255, 0.15)",
        stroke_width=3,
        stroke_color="#00A6FF",
        background_image=pil_image,
        update_streamlit=True,
        height=canvas_h,
        width=canvas_w,
        drawing_mode="point",
        point_display_radius=7,
        key=f"{key}_canvas_{st.session_state[reset_key]}",
    )

    points = []
    if canvas.json_data and canvas.json_data.get("objects"):
        for obj in canvas.json_data["objects"]:
            if obj.get("type") not in {"circle", "point", None}:
                continue
            left = float(obj.get("left", obj.get("x", 0.0)))
            top = float(obj.get("top", obj.get("y", 0.0)))
            width = float(obj.get("width", 0.0))
            height = float(obj.get("height", 0.0))
            # Fabric canvas stores a circle's top-left plus its bounding box.
            cx = left + width / 2.0
            cy = top + height / 2.0
            points.append((cx / scale, cy / scale))
    st.caption(f"Selected points: {len(points)}")
    return points, canvas


def show_stereo_controls(prefix: str):
    col1, col2 = st.columns(2)
    with col1:
        num_disp = st.select_slider(
            "Disparity search range (pixels)",
            options=list(range(16, 257, 16)),
            value=128,
            key=f"{prefix}_num_disp",
            help="Increase this if the cameras are farther apart or the object is close. Must be a multiple of 16.",
        )
    with col2:
        block_size = st.select_slider(
            "Matching block size",
            options=[3, 5, 7, 9, 11],
            value=5,
            key=f"{prefix}_block_size",
            help="Larger blocks can reduce noise but may blur depth boundaries.",
        )
    return int(num_disp), int(block_size)


def get_calibration():
    uploaded = st.sidebar.file_uploader("Stereo calibration (.npz)", type=["npz"], key="stereo_calibration_upload")
    if uploaded is not None:
        try:
            return load_stereo_calibration(uploaded.getvalue()), uploaded.name
        except Exception as exc:
            st.sidebar.error(f"Could not load calibration: {exc}")
            return None, None
    default_path = PROJECT_ROOT / "calibration" / "stereo_calibration.npz"
    if default_path.exists():
        try:
            return load_stereo_calibration(default_path), str(default_path.relative_to(PROJECT_ROOT))
        except Exception as exc:
            st.sidebar.error(f"Could not load local calibration: {exc}")
    st.sidebar.info("Upload a stereo calibration file, or create one with src/calibrate_stereo.py.")
    return None, None


def process_pair(left, right, calibration, num_disp, block_size):
    left_rect, right_rect = rectify_pair(left, right, calibration)
    disparity = compute_disparity(left_rect, right_rect, num_disparities=num_disp, block_size=block_size)
    return left_rect, right_rect, disparity


def show_3d_points(points_3d, disparities):
    rows = []
    for i, (point, disp) in enumerate(zip(points_3d, disparities), start=1):
        rows.append({
            "Point": f"P{i}",
            "X (mm)": round(float(point[0]), 2),
            "Y (mm)": round(float(point[1]), 2),
            "Z / depth (mm)": round(float(point[2]), 2),
            "Disparity (px)": round(float(disp), 2),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)


def object_measurement_tab(calibration):
    st.subheader("Problem 1 — Object dimension estimation using calibrated stereo")
    st.write("Upload a synchronized left/right image pair captured with the calibrated stereo rig. Select the object vertices in the rectified left image.")
    left_upload = st.file_uploader("Left-camera image", type=["jpg", "jpeg", "png"], key="p1_left_image")
    right_upload = st.file_uploader("Right-camera image", type=["jpg", "jpeg", "png"], key="p1_right_image")
    if not left_upload or not right_upload:
        st.info("You need both images from the same fixed stereo setup.")
        return
    try:
        left, right = decode_image(left_upload), decode_image(right_upload)
        num_disp, block_size = show_stereo_controls("p1")
        left_rect, right_rect, disparity = process_pair(left, right, calibration, num_disp, block_size)
    except Exception as exc:
        st.error(f"Stereo processing failed: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB), caption="Rectified left image", use_container_width=True)
    with col2:
        st.image(cv2.cvtColor(disparity_preview(disparity), cv2.COLOR_BGR2RGB), caption="Disparity preview (colour is relative, not a depth scale)", use_container_width=True)

    shape = st.selectbox("Object shape", ["Rectangle", "Circle", "Polygon"], key="p1_shape")
    if shape == "Rectangle":
        instruction = "Click 4 corners clockwise: top-left, top-right, bottom-right, bottom-left."
        expected = 4
    elif shape == "Circle":
        instruction = "Click 2 opposite points across the circle to estimate its diameter."
        expected = 2
    else:
        instruction = "Click each polygon vertex in order around the boundary (clockwise or counter-clockwise)."
        expected = None
    points, _ = draw_points(left_rect, f"p1_object_{left_upload.name}", instruction)
    known_width_cm = known_height_cm = known_diameter_cm = 0.0
    if shape == "Rectangle":
        k1, k2 = st.columns(2)
        known_width_cm = k1.number_input("Known width for validation (cm; optional)", min_value=0.0, value=0.0, step=0.1, key="p1_known_width")
        known_height_cm = k2.number_input("Known height/length for validation (cm; optional)", min_value=0.0, value=0.0, step=0.1, key="p1_known_height")
    elif shape == "Circle":
        known_diameter_cm = st.number_input("Known diameter for validation (cm; optional)", min_value=0.0, value=0.0, step=0.1, key="p1_known_diameter")
    if shape == "Polygon":
        min_ok = len(points) >= 3
    else:
        min_ok = len(points) == expected
    if points:
        st.write("Selected image coordinates (pixels):", [(round(x, 1), round(y, 1)) for x, y in points])
    if st.button("Estimate object dimensions", type="primary", key="p1_calculate"):
        if not min_ok:
            st.error(f"Select {'at least 3 vertices' if shape == 'Polygon' else f'exactly {expected} points'} before calculating.")
            return
        try:
            points_3d, disparities = triangulate_clicked_points(points, disparity, calibration.Q)
            st.success("3-D reconstruction completed.")
            show_3d_points(points_3d, disparities)
            if shape == "Circle":
                diameter = float(np.linalg.norm(points_3d[1] - points_3d[0]))
                st.metric("Estimated diameter", f"{diameter / 10.0:.2f} cm", f"{diameter:.1f} mm")
                if known_diameter_cm > 0:
                    absolute_error = abs(diameter / 10.0 - known_diameter_cm)
                    st.write(f"Validation absolute error: **{absolute_error:.2f} cm** ({100.0 * absolute_error / known_diameter_cm:.2f}%).")
            else:
                edge_lengths = polygon_edge_lengths(points_3d, closed=True)
                st.markdown("**Estimated edge dimensions**")
                st.dataframe(
                    [{"Edge": f"P{i+1}–P{(i+1) % len(points_3d) + 1}", "Length (mm)": round(v, 2), "Length (cm)": round(v / 10.0, 2)} for i, v in enumerate(edge_lengths)],
                    use_container_width=True,
                    hide_index=True,
                )
                if shape == "Rectangle":
                    width_mm = (edge_lengths[0] + edge_lengths[2]) / 2.0
                    height_mm = (edge_lengths[1] + edge_lengths[3]) / 2.0
                    m1, m2 = st.columns(2)
                    m1.metric("Estimated width", f"{width_mm / 10.0:.2f} cm")
                    m2.metric("Estimated height / length", f"{height_mm / 10.0:.2f} cm")
                    if known_width_cm > 0 or known_height_cm > 0:
                        validation_rows = []
                        if known_width_cm > 0:
                            err = abs(width_mm / 10.0 - known_width_cm)
                            validation_rows.append({"Dimension": "Width", "Reference (cm)": known_width_cm, "Estimated (cm)": width_mm / 10.0, "Absolute error (cm)": err, "Absolute error (%)": 100.0 * err / known_width_cm})
                        if known_height_cm > 0:
                            err = abs(height_mm / 10.0 - known_height_cm)
                            validation_rows.append({"Dimension": "Height/length", "Reference (cm)": known_height_cm, "Estimated (cm)": height_mm / 10.0, "Absolute error (cm)": err, "Absolute error (%)": 100.0 * err / known_height_cm})
                        st.dataframe(validation_rows, use_container_width=True, hide_index=True)
            st.caption("Dimensions are metric because stereo calibration used a checkerboard square size entered in millimeters. Review point placement and disparity quality before reporting results.")
        except Exception as exc:
            st.error(f"Could not estimate dimensions: {exc}")


def module6_sequential_demo_tab():
    """Display the measured Grand Eats panel from the existing Module 6 views.

    This is explicitly a sequential calibrated multi-view demonstration, not a
    simultaneous fixed-rig stereo capture. It remains available even when the
    new fixed stereo calibration file has not yet been created.
    """
    st.subheader("Problem 1 — Reused Module 6 measurement demonstration")
    st.warning(
        "This demonstration uses two sequential views from the same moving camera. "
        "It shows the metric multi-view reconstruction method we developed from Module 6, "
        "but it is not a simultaneous fixed two-camera stereo capture. Confirm with the "
        "instructor whether this satisfies the calibrated-stereo wording before using it "
        "as the final Problem 1 experiment."
    )

    results_path = PROJECT_ROOT / "outputs" / "module6_validation" / "menu_panel_metric_measurement.json"
    csv_path = PROJECT_ROOT / "outputs" / "module6_validation" / "menu_panel_3d_corners.csv"
    view1_path = PROJECT_ROOT / "outputs" / "module6_validation" / "menu_panel_view1_annotated.jpg"
    view2_path = PROJECT_ROOT / "outputs" / "module6_validation" / "menu_panel_view2_annotated.jpg"

    if not results_path.exists():
        st.info("The Module 6 demonstration results are not present. Run `python src/measure_module6_object.py` from the project root first.")
        return

    import json
    results = json.loads(results_path.read_text(encoding="utf-8"))
    metric = results["metric_triangulation"]
    matching = results["matching"]

    st.markdown(
        "The selected object is the rectangular grey/maroon **Grand Eats banner panel**. "
        "The food photograph below the panel is excluded. The four boundary points were "
        "selected manually in View 1 and transferred to View 2 using the A4-plane homography."
    )

    image_col1, image_col2 = st.columns(2)
    for column, image_path, caption in [
        (image_col1, view1_path, "View 1 — manually selected banner corners"),
        (image_col2, view2_path, "View 2 — corresponding corners transferred by homography"),
    ]:
        with column:
            if image_path.exists():
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is not None:
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=caption, use_container_width=True)
            else:
                st.caption(f"Missing preview: {image_path.name}")

    st.markdown("**Preliminary metric dimensions from triangulated corners**")
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated width", f"{metric['estimated_width_cm']:.2f} cm")
    m2.metric("Estimated height", f"{metric['estimated_height_cm']:.2f} cm")
    m3.metric("Estimated sequential-view baseline", f"{metric['baseline_between_sequential_view_positions_mm']:.1f} mm")

    st.caption("These dimensions are estimates from the reconstructed 3D corners. They have not yet been checked against a physical ruler, so no measurement-accuracy claim is made.")

    edge_names = ["Top", "Right", "Bottom", "Left"]
    edge_lengths = metric["edge_lengths_mm_top_right_bottom_left"]
    st.markdown("**Individual edge lengths**")
    st.dataframe(
        [
            {"Edge": name, "Length (mm)": round(float(value), 2), "Length (cm)": round(float(value) / 10.0, 2)}
            for name, value in zip(edge_names, edge_lengths)
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Estimated depth (Z) of each corner from each camera pose**")
    z1 = metric["view1_depth_Z_mm_by_corner"]
    z2 = metric["view2_depth_Z_mm_by_corner"]
    corner_names = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
    st.dataframe(
        [
            {"Corner": name, "View 1 Z (mm)": round(float(a), 2), "View 2 Z (mm)": round(float(b), 2)}
            for name, a, b in zip(corner_names, z1, z2)
        ],
        use_container_width=True,
        hide_index=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Good SIFT matches", f"{matching['good_sift_matches']:,}")
    c2.metric("RANSAC inliers", f"{matching['ransac_inliers']:,}")
    c3.metric("Inliers on A4 sheet", f"{matching['on_sheet_inliers']:,}")

    e1, e2 = st.columns(2)
    e1.metric("Mean reprojection error — View 1", f"{metric['mean_reprojection_error_view1_px']:.3f} px")
    e2.metric("Mean reprojection error — View 2", f"{metric['mean_reprojection_error_view2_px']:.3f} px")

    st.markdown("**Planar-reference consistency check**")
    cross = results["planar_reference_cross_check"]
    st.write(
        f"Using the known A4 plane directly gives approximately "
        f"{cross['average_width_mm'] / 10.0:.2f} cm × "
        f"{cross['average_height_mm'] / 10.0:.2f} cm. "
        "This is a consistency check against the A4 reference geometry, not independent ground truth."
    )

    with st.expander("Method and limitations"):
        st.write("1. SIFT features were matched between the two views.")
        st.write("2. RANSAC estimated a homography and rejected inconsistent matches.")
        st.write("3. The selected banner corners from View 1 were mapped to View 2 because the banner lies on the same flat A4 sheet.")
        st.write("4. The calibrated camera intrinsics and metric camera poses were used to triangulate the four corners.")
        st.write("5. Euclidean distances between adjacent 3D corners produced the four edge lengths.")
        for limitation in results.get("limitations", []):
            st.write(f"- {limitation}")

    if csv_path.exists():
        st.download_button(
            "Download triangulated corner coordinates (CSV)",
            data=csv_path.read_bytes(),
            file_name="menu_panel_3d_corners.csv",
            mime="text/csv",
        )
    st.download_button(
        "Download measurement details (JSON)",
        data=results_path.read_bytes(),
        file_name="menu_panel_metric_measurement.json",
        mime="application/json",
    )


def room_measurement_tab(calibration):
    st.subheader("Problem 3 — Room dimensions from stereo videos")
    st.write("Upload synchronized videos from the left and right cameras of a rigid stereo rig. Choose a frame where the floor and ceiling corners of a rectangular room are visible.")
    left_video = st.file_uploader("Left-camera room video", type=["mp4", "mov", "avi", "m4v"], key="p3_left_video")
    right_video = st.file_uploader("Right-camera room video", type=["mp4", "mov", "avi", "m4v"], key="p3_right_video")
    if not left_video or not right_video:
        st.info("Both synchronized room videos are required. Use the same frame rate and resolution as stereo calibration.")
        return
    try:
        meta_l = get_video_metadata(left_video)
        meta_r = get_video_metadata(right_video)
        st.caption(f"Left: {meta_l['width']}×{meta_l['height']} at {meta_l['fps']:.2f} FPS ({meta_l['frames']} frames) | Right: {meta_r['width']}×{meta_r['height']} at {meta_r['fps']:.2f} FPS ({meta_r['frames']} frames)")
        if (meta_l["width"], meta_l["height"]) != (calibration.image_size[0], calibration.image_size[1]):
            st.warning("The uploaded video resolution differs from the stereo calibration resolution. The app will reject frames unless the resolution matches.")
        max_frame = max(0, meta_l["frames"] - 1)
        frame_index = st.slider("Frame index from left video", min_value=0, max_value=max_frame, value=min(max_frame, max_frame // 2), key="p3_frame_index")
        right_offset = st.number_input("Right-video frame offset", min_value=-1000, max_value=1000, value=0, step=1, key="p3_offset", help="Use 0 for synchronized videos. Adjust only if one recording started earlier.")
        right_index = int(frame_index + right_offset)
        if right_index < 0 or right_index >= meta_r["frames"]:
            st.error("The selected right-video frame is outside the video range.")
            return
        left_frame = extract_video_frame(left_video, frame_index)
        right_frame = extract_video_frame(right_video, right_index)
        num_disp, block_size = show_stereo_controls("p3")
        left_rect, right_rect, disparity = process_pair(left_frame, right_frame, calibration, num_disp, block_size)
    except Exception as exc:
        st.error(f"Could not load or process the room videos: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB), caption=f"Rectified left frame {frame_index}", use_container_width=True)
    with col2:
        st.image(cv2.cvtColor(disparity_preview(disparity), cv2.COLOR_BGR2RGB), caption="Stereo disparity preview", use_container_width=True)

    instruction = (
        "Select exactly 8 room corners in this order: F1, F2, F3, F4 around the floor clockwise; "
        "then C1, C2, C3, C4 on the ceiling directly above F1, F2, F3, F4 respectively. "
        "Avoid corners hidden by furniture or weakly textured surfaces."
    )
    points, _ = draw_points(left_rect, f"p3_room_{left_video.name}_{frame_index}", instruction)
    k1, k2, k3 = st.columns(3)
    true_width_m = k1.number_input("Known room width (m; optional)", min_value=0.0, value=0.0, step=0.1, key="p3_true_width")
    true_length_m = k2.number_input("Known room length (m; optional)", min_value=0.0, value=0.0, step=0.1, key="p3_true_length")
    true_height_m = k3.number_input("Known room height (m; optional)", min_value=0.0, value=0.0, step=0.1, key="p3_true_height")
    if st.button("Estimate room dimensions", type="primary", key="p3_calculate"):
        if len(points) != 8:
            st.error(f"Select exactly 8 points. Current selection: {len(points)}.")
            return
        try:
            points_3d, disparities = triangulate_clicked_points(points, disparity, calibration.Q, radius=5)
            result = room_dimensions_from_8_corners(points_3d)
            st.success("Room corner reconstruction completed.")
            show_3d_points(points_3d, disparities)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Width", f"{result['width_mm'] / 1000:.2f} m")
            m2.metric("Length", f"{result['length_mm'] / 1000:.2f} m")
            m3.metric("Height", f"{result['height_mm'] / 1000:.2f} m")
            m4.metric("Approx. volume", f"{result['volume_m3']:.2f} m³")
            validation = []
            for label, estimated_mm, reference_m in [
                ("Width", result["width_mm"], true_width_m),
                ("Length", result["length_mm"], true_length_m),
                ("Height", result["height_mm"], true_height_m),
            ]:
                if reference_m > 0:
                    estimated_m = estimated_mm / 1000.0
                    error_m = abs(estimated_m - reference_m)
                    validation.append({"Dimension": label, "Reference (m)": reference_m, "Estimated (m)": estimated_m, "Absolute error (m)": error_m, "Absolute error (%)": 100.0 * error_m / reference_m})
            if validation:
                st.markdown("**Comparison with tape-measure reference**")
                st.dataframe(validation, use_container_width=True, hide_index=True)
            st.caption("The room is approximated as a rectangular prism. Results depend on visible, correctly paired corners and reliable disparity at each selected point.")
            st.json({k: [round(float(v), 2) for v in value] if isinstance(value, list) else round(float(value), 4) for k, value in result.items()})
        except Exception as exc:
            st.error(f"Could not estimate room dimensions: {exc}")



@st.cache_resource(show_spinner="Loading ETH3D stereo calibration...")
def cached_eth3d_sequence(dataset_root: str):
    """Cache the ETH3D sequence and its stereo rectification maps."""
    return load_eth3d_sequence(dataset_root)


def eth3d_room_sequence_tab():
    """Demonstrate synchronized calibrated stereo using the ETH3D room sequence."""
    st.subheader("Problem 3 — ETH3D room sequence (calibrated stereo)")
    st.write(
        "This tab uses the ETH3D `sfm_lab_room_1` sequence. Each timestamp has a "
        "synchronized image from each camera. The application rectifies the pair, "
        "computes disparity, and converts selected pixels into 3-D coordinates."
    )
    st.warning(
        "This is a cluttered laboratory-room sequence, not a residential-house video. "
        "It is useful for demonstrating the stereo pipeline, but the dataset does not "
        "include independently measured room length, width, and height. Do not present "
        "the output as verified room dimensions without external ground truth."
    )

    dataset_root = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    if not dataset_root.exists():
        st.info(
            "The ETH3D images are not installed in this project folder yet. Download the "
            "combined dataset ZIP, then extract it with the setup command below."
        )
        st.code(
            'python src\\prepare_eth3d_dataset.py "C:\\path\\to\\eth3d_sfm_lab_room_1_combined.zip"',
            language="powershell",
        )
        st.caption(
            "The command creates data/eth3d/sfm_lab_room_1 with rgb, rgb2, both "
            "calibration files, and the stereo transform."
        )
        return

    try:
        sequence = cached_eth3d_sequence(str(dataset_root))
    except Exception as exc:
        st.error(f"Could not load the ETH3D sequence: {exc}")
        return

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Synchronized stereo pairs", f"{sequence.frame_count}")
    metric_col2.metric("Image size after crop", f"{sequence.image_size[0]} × {sequence.image_size[1]}")
    metric_col3.metric("Stereo baseline", f"{sequence.baseline_units:.5f} calibration units")

    st.caption(
        "Camera 2 (rgb2) is used as the left view and camera 1 (rgb) as the right view. "
        "ETH3D documents the transform direction and pinhole intrinsics, but its SLAM "
        "format page does not explicitly label the translation unit. Therefore, raw 3-D "
        "results are reported in calibration units unless a metric scale is confirmed."
    )

    frame_index = st.slider(
        "Select synchronized frame",
        min_value=0,
        max_value=sequence.frame_count - 1,
        value=min(40, sequence.frame_count - 1),
        key="eth3d_frame_index",
        help="Both camera images use the same timestamp and frame index.",
    )
    num_disp, block_size = show_stereo_controls("eth3d")

    try:
        frame = sequence.get_rectified_pair(int(frame_index))
        disparity = compute_eth3d_disparity(
            frame.left_rectified, frame.right_rectified,
            num_disparities=num_disp, block_size=block_size,
        )
        xyz_map, valid_depth = depth_map_from_disparity(disparity, sequence.Q)
        depth_vis = eth3d_depth_preview(disparity, sequence.Q)
    except Exception as exc:
        st.error(f"Could not process ETH3D frame {frame_index}: {exc}")
        return

    valid_fraction = float(np.mean(valid_depth))
    if np.any(valid_depth):
        depth_values = xyz_map[:, :, 2][valid_depth]
        median_depth = float(np.median(depth_values))
        depth_low, depth_high = np.percentile(depth_values, [5, 95])
    else:
        median_depth = float("nan")
        depth_low = depth_high = float("nan")

    left_col, right_col = st.columns(2)
    with left_col:
        st.image(
            cv2.cvtColor(frame.left_rectified, cv2.COLOR_BGR2RGB),
            caption=f"Rectified left image — camera 2 — frame {frame_index}",
            use_container_width=True,
        )
    with right_col:
        st.image(
            cv2.cvtColor(frame.right_rectified, cv2.COLOR_BGR2RGB),
            caption=f"Rectified right image — camera 1 — frame {frame_index}",
            use_container_width=True,
        )

    disparity_col, depth_col = st.columns(2)
    with disparity_col:
        st.image(
            cv2.cvtColor(disparity_preview(disparity), cv2.COLOR_BGR2RGB),
            caption="Disparity map (relative colour scale)",
            use_container_width=True,
        )
    with depth_col:
        st.image(
            cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB),
            caption="Depth preview (relative colour scale)",
            use_container_width=True,
        )

    quality1, quality2 = st.columns(2)
    quality1.metric("Pixels with valid positive depth", f"{valid_fraction * 100:.1f}%")
    quality2.metric(
        "Median reconstructed depth",
        f"{median_depth:.3f} calibration units" if np.isfinite(median_depth) else "Unavailable",
    )
    st.caption(
        f"Frame timestamp: {frame.timestamp} s. The 5th–95th percentile depth range is "
        f"{depth_low:.3f}–{depth_high:.3f} calibration units. Depth-map colors are normalized "
        "for visualization; they are not a calibrated legend."
        if np.isfinite(median_depth) else "No valid positive depth was found in this frame."
    )

    with st.expander("Camera calibration and processing details"):
        st.write("**Camera 2 (left) intrinsics:**")
        st.code(np.array2string(sequence.K_left, precision=4))
        st.write("**Camera 1 (right) intrinsics after centre-crop adjustment:**")
        st.code(np.array2string(sequence.K_right, precision=4))
        st.write("**Camera 2 to camera 1 rotation:**")
        st.code(np.array2string(sequence.R_left_to_right, precision=6))
        st.write("**Camera 2 to camera 1 translation:**")
        st.code(np.array2string(sequence.T_left_to_right.reshape(-1), precision=8))
        st.write(
            "The RGB images are already undistorted pinhole images, but ETH3D states "
            "that the two RGB views are not rectified. The app performs stereo rectification "
            "using the supplied intrinsics and relative pose before running StereoSGBM."
        )

    st.markdown("### Estimate dimensions from selected room corners")
    st.write(
        "For a roughly rectangular room, select eight corresponding corners in the "
        "rectified left image. All eight points must be visible and have valid disparity "
        "in this same stereo pair."
    )
    instruction = (
        "Click exactly 8 points in this order: F1, F2, F3, F4 around the floor boundary "
        "clockwise; then C1, C2, C3, C4 on the ceiling directly above F1, F2, F3, F4. "
        "Select textured pixels slightly inside each corner, not on a silhouette or blank edge."
    )
    points, _ = draw_points(
        frame.left_rectified,
        f"eth3d_room_corners_{frame_index}",
        instruction,
    )
    meters_per_unit = st.number_input(
        "Optional conversion: metres per calibration unit (leave 0 if not confirmed)",
        min_value=0.0,
        value=0.0,
        step=0.01,
        format="%.5f",
        key="eth3d_meters_per_unit",
        help=(
            "Enter a conversion only when the unit of the ETH3D camera translation has "
            "been verified. Leaving this at 0 keeps all results in the source calibration units."
        ),
    )

    if st.button("Estimate ETH3D room dimensions", type="primary", key="eth3d_room_calculate"):
        if len(points) != 8:
            st.error(f"Select exactly 8 room corners. Current selection: {len(points)}.")
            return
        try:
            points_3d, point_disparities = triangulate_clicked_points(
                points, disparity, sequence.Q, radius=5
            )
            dimensions = room_dimensions_from_8_corners_in_units(points_3d)
            names = ["F1", "F2", "F3", "F4", "C1", "C2", "C3", "C4"]
            point_rows = [
                {
                    "Point": name,
                    "X (calibration units)": round(float(point[0]), 5),
                    "Y (calibration units)": round(float(point[1]), 5),
                    "Z / depth (calibration units)": round(float(point[2]), 5),
                    "Disparity (pixels)": round(float(disp), 3),
                }
                for name, point, disp in zip(names, points_3d, point_disparities)
            ]
            st.success("The eight selected points were triangulated.")
            st.dataframe(point_rows, use_container_width=True, hide_index=True)

            if meters_per_unit > 0:
                unit_label = "m"
                width = dimensions["width"] * meters_per_unit
                length = dimensions["length"] * meters_per_unit
                height = dimensions["height"] * meters_per_unit
                volume = dimensions["volume"] * (meters_per_unit ** 3)
                st.caption(
                    f"Converted using {meters_per_unit:.5f} metres per calibration unit. "
                    "Treat this as a metric result only if the conversion is supported by the dataset calibration."
                )
            else:
                unit_label = "calibration units"
                width = dimensions["width"]
                length = dimensions["length"]
                height = dimensions["height"]
                volume = dimensions["volume"]
                st.warning(
                    "The source calibration unit has not been confirmed as metres. "
                    "These are reconstructed dimensions in calibration units, not verified metre measurements."
                )

            a, b, c, d = st.columns(4)
            a.metric(f"Estimated width ({unit_label})", f"{width:.3f}")
            b.metric(f"Estimated length ({unit_label})", f"{length:.3f}")
            c.metric(f"Estimated height ({unit_label})", f"{height:.3f}")
            d.metric(f"Approx. volume ({unit_label}³)", f"{volume:.3f}")

            json_result = {
                "dataset": "ETH3D sfm_lab_room_1",
                "frame_index": int(frame_index),
                "timestamp_seconds": frame.timestamp,
                "camera_order": "left=rgb2/camera2; right=rgb/camera1",
                "baseline_calibration_units": sequence.baseline_units,
                "meters_per_calibration_unit": meters_per_unit if meters_per_unit > 0 else None,
                "valid_depth_fraction": valid_fraction,
                "dimensions_in_calibration_units": dimensions,
                "points_3d_in_calibration_units": {
                    name: [float(v) for v in point]
                    for name, point in zip(names, points_3d)
                },
                "point_disparities_px": [float(v) for v in point_disparities],
                "limitations": [
                    "ETH3D describes sfm_lab_room_1 as a cluttered laboratory-room sequence, not a residential house.",
                    "The dataset does not provide independently measured room width, length, and height.",
                    "Dimensions depend on manually selected corners and stereo disparity quality.",
                    "The translation length unit is not explicitly stated in the ETH3D SLAM format page; metric conversion must be justified separately.",
                ],
            }
            import json
            st.download_button(
                "Download ETH3D room measurement results (JSON)",
                data=json.dumps(json_result, indent=2).encode("utf-8"),
                file_name=f"eth3d_room_measurement_frame_{frame_index:03d}.json",
                mime="application/json",
            )
        except Exception as exc:
            st.error(f"Could not estimate the room dimensions: {exc}")


def main():
    st.title("CSC 8830 — Assignment 7")
    st.caption("Object measurement, uncalibrated-stereo theory support, and room dimensions")
    calibration, cal_name = get_calibration()
    if calibration is None:
        st.sidebar.warning("No fixed-rig stereo calibration loaded.")
        st.sidebar.markdown(
            "For the simultaneous stereo workflow, place matching checkerboard image pairs in "
            "`calibration/stereo_left/` and `calibration/stereo_right/`, then run "
            "`python src/calibrate_stereo.py`."
        )
    else:
        st.sidebar.success(f"Loaded: {cal_name}")
        st.sidebar.write(f"Image size: {calibration.image_size[0]} × {calibration.image_size[1]}")
        st.sidebar.write(f"Estimated baseline: {calibration.baseline_mm:.2f} mm")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Problem 1 — Fixed stereo",
        "Problem 1 — Module 6 demonstration",
        "Problem 3 — Upload videos",
        "Problem 3 — ETH3D dataset",
    ])
    with tab1:
        if calibration is None:
            st.info("The fixed-rig calibrated-stereo measurement workflow is implemented, but it needs a stereo calibration file created from paired checkerboard images.")
        else:
            object_measurement_tab(calibration)
    with tab2:
        module6_sequential_demo_tab()
    with tab3:
        if calibration is None:
            st.info("The upload-based room-measurement workflow needs synchronized left/right room videos and a fixed-rig stereo calibration file.")
        else:
            room_measurement_tab(calibration)
    with tab4:
        eth3d_room_sequence_tab()

    st.divider()
    st.caption(
        "Stereo methods: fixed-rig calibration/rectification, ETH3D calibrated stereo "
        "rectification and SGBM depth, 3-D reprojection, and Euclidean dimensions. "
        "The Module 6 tab remains a separate sequential calibrated multi-view demo."
    )


if __name__ == "__main__":
    main()
