#!/usr/bin/env python3
"""CSC 8830 Assignment 7 web application.

Problem 1: estimate dimensions of an object using calibrated stereo.
Problem 3: inspect RGB-D room data and build single-frame 3D point clouds.

Run from the project root:
    streamlit run app/app.py

The app requires a stereo_calibration.npz produced by src/calibrate_stereo.py.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image



def _safe_extract_uploaded_zip(uploaded_file, session_key: str) -> Path:
    """Extract an uploaded ZIP once per Streamlit session, rejecting unsafe paths."""
    payload = uploaded_file.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    cached = st.session_state.get(session_key)
    if cached and cached.get("digest") == digest and Path(cached.get("path", "")).is_dir():
        return Path(cached["path"])

    target = Path(tempfile.mkdtemp(prefix="csc8830_upload_")).resolve()
    total_uncompressed = 0
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for info in archive.infolist():
                member = Path(info.filename)
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError("The ZIP contains an unsafe file path.")
                total_uncompressed += info.file_size
                if total_uncompressed > 2 * 1024 * 1024 * 1024:
                    raise ValueError("The uncompressed dataset exceeds the 2 GB upload limit.")
            archive.extractall(target)
    except Exception:
        import shutil
        shutil.rmtree(target, ignore_errors=True)
        raise

    st.session_state[session_key] = {"path": str(target), "digest": digest}
    return target


def _find_eth3d_root(extracted_root: Path) -> Path | None:
    """Find the folder containing the ETH3D stereo images and calibration files."""
    candidates = [extracted_root, *[p for p in extracted_root.rglob("*") if p.is_dir()]]
    for folder in candidates:
        if (
            (folder / "rgb").is_dir()
            and (folder / "rgb2").is_dir()
            and (folder / "calibration.txt").is_file()
            and (folder / "calibration2.txt").is_file()
            and (folder / "extrinsics_1_2.txt").is_file()
        ):
            return folder
    return None


def _find_rgbd_root(extracted_root: Path) -> Path | None:
    """Find the folder containing paired colors/ and depth/ directories."""
    candidates = [extracted_root, *[p for p in extracted_root.rglob("*") if p.is_dir()]]
    for folder in candidates:
        if (folder / "colors").is_dir() and (folder / "depth").is_dir():
            return folder
    return None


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
        st.caption("For each required corner, click and drag a very small circle centered on the corner. Draw them in the requested order.")

    canvas = st_canvas(
        fill_color="rgba(0, 160, 255, 0.15)",
        stroke_width=3,
        stroke_color="#00A6FF",
        background_image=pil_image,
        update_streamlit=True,
        height=canvas_h,
        width=canvas_w,
        drawing_mode="circle",
        point_display_radius=7,
        key=f"{key}_canvas_{st.session_state[reset_key]}",
    )

    points = []
    canvas_objects = []
    if canvas.json_data:
        canvas_objects = canvas.json_data.get("objects") or []

    # Drawable-canvas/Fabric versions may serialize point markers using
    # different object types and origins. Accept all geometric marker objects.
    for obj in canvas_objects:
        if not isinstance(obj, dict):
            continue
        obj_type = str(obj.get("type", "")).lower()
        if obj_type in {"image", "background", "textbox", "text", "i-text"}:
            continue

        left = obj.get("left", obj.get("x"))
        top = obj.get("top", obj.get("y"))
        if left is None or top is None:
            continue

        left = float(left)
        top = float(top)
        width = float(obj.get("width") or 0.0)
        height = float(obj.get("height") or 0.0)
        origin_x = str(obj.get("originX", "left")).lower()
        origin_y = str(obj.get("originY", "top")).lower()

        cx = left if origin_x == "center" else left + width / 2.0
        cy = top if origin_y == "center" else top + height / 2.0

        if width == 0.0 and "radius" in obj and origin_x != "center":
            cx = left + float(obj["radius"])
        if height == 0.0 and "radius" in obj and origin_y != "center":
            cy = top + float(obj["radius"])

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



def eth3d_object_measurement_demo():
    """Demonstrate object-size estimation from ETH3D's synchronized calibrated stereo pair."""
    st.subheader("Problem 1 — Object measurement using ETH3D calibrated stereo")
    st.write(
        "This demonstration uses synchronized left/right images and the supplied "
        "camera intrinsics and relative pose from the ETH3D stereo sequence. "
        "The images are rectified, disparity is estimated, and selected object points "
        "are reprojected into 3-D."
    )
    st.info(
        "The ETH3D SLAM documentation describes the camera transformation but does not "
        "explicitly state its translation unit. Therefore, this demo reports depth and "
        "object dimensions in calibration units. Do not label them cm or metres unless "
        "the dataset's metric scale is independently confirmed."
    )

    uploaded_zip = st.file_uploader(
        "Upload the ETH3D combined dataset ZIP",
        type=["zip"],
        key="p1_eth3d_zip",
        help="The ZIP must contain rgb/, rgb2/, calibration.txt, calibration2.txt, and extrinsics_1_2.txt.",
    )
    dataset_root = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    if uploaded_zip is not None:
        try:
            extracted = _safe_extract_uploaded_zip(uploaded_zip, "p1_eth3d_extracted")
            found_root = _find_eth3d_root(extracted)
            if found_root is None:
                st.error("This ZIP does not contain the expected ETH3D stereo folders and calibration files.")
                return
            dataset_root = found_root
            st.success("ETH3D dataset uploaded and its stereo files were found.")
        except Exception as exc:
            st.error(f"Could not extract the ETH3D ZIP: {exc}")
            return
    elif not dataset_root.exists():
        st.info("Upload the combined ETH3D dataset ZIP to use this demonstration.")
        return

    try:
        sequence = cached_eth3d_sequence(str(dataset_root))
    except Exception as exc:
        st.error(f"Could not load ETH3D stereo calibration: {exc}")
        return

    st.caption(
        f"{sequence.frame_count} synchronized stereo pairs · "
        f"{sequence.image_size[0]} × {sequence.image_size[1]} pixels · "
        f"baseline {sequence.baseline_units:.5f} calibration units"
    )

    frame_index = st.slider(
        "Select synchronized stereo pair",
        min_value=0,
        max_value=sequence.frame_count - 1,
        value=min(40, sequence.frame_count - 1),
        key="p1_eth3d_frame",
    )
    num_disp, block_size = show_stereo_controls("p1_eth3d")

    try:
        frame = sequence.get_rectified_pair(int(frame_index))
        disparity = compute_eth3d_disparity(
            frame.left_rectified,
            frame.right_rectified,
            num_disparities=num_disp,
            block_size=block_size,
        )
    except Exception as exc:
        st.error(f"Could not process the stereo pair: {exc}")
        return

    image_col, disparity_col = st.columns(2)
    with image_col:
        st.image(
            cv2.cvtColor(frame.left_rectified, cv2.COLOR_BGR2RGB),
            caption=f"Rectified left image — frame {frame_index}",
            use_container_width=True,
        )
    with disparity_col:
        st.image(
            cv2.cvtColor(disparity_preview(disparity), cv2.COLOR_BGR2RGB),
            caption="Disparity preview",
            use_container_width=True,
        )

    shape = st.selectbox(
        "Object shape",
        ["Rectangle", "Circle", "Polygon"],
        key="p1_eth3d_shape",
    )
    if shape == "Rectangle":
        instruction = "Click the 4 object corners clockwise: top-left, top-right, bottom-right, bottom-left."
        expected = 4
    elif shape == "Circle":
        instruction = "Click 2 opposite points across the circular object to estimate its diameter."
        expected = 2
    else:
        instruction = "Click each polygon vertex in order around the object's boundary."
        expected = None

    points, _ = draw_points(
        frame.left_rectified,
        f"p1_eth3d_object_{frame_index}_{shape}",
        instruction,
    )
    enough_points = len(points) == expected if expected is not None else len(points) >= 3

    if st.button("Estimate object size", type="primary", key="p1_eth3d_measure"):
        if not enough_points:
            st.error(
                f"Select {'at least 3 vertices' if expected is None else f'exactly {expected} points'} first."
            )
            return
        try:
            points_3d, point_disparities = triangulate_clicked_points(
                points, disparity, sequence.Q, radius=5
            )
            st.success("Selected object points reconstructed in 3-D.")

            point_rows = []
            for index, (point, disp) in enumerate(zip(points_3d, point_disparities), start=1):
                point_rows.append({
                    "Point": f"P{index}",
                    "X (calibration units)": round(float(point[0]), 5),
                    "Y (calibration units)": round(float(point[1]), 5),
                    "Z / depth (calibration units)": round(float(point[2]), 5),
                    "Disparity (pixels)": round(float(disp), 3),
                })
            st.markdown("**3-D coordinates and estimated depth Z**")
            st.dataframe(point_rows, use_container_width=True, hide_index=True)

            if shape == "Circle":
                diameter = float(np.linalg.norm(points_3d[1] - points_3d[0]))
                st.metric("Estimated diameter (calibration units)", f"{diameter:.5f}")
            else:
                edges = polygon_edge_lengths(points_3d, closed=True)
                st.markdown("**Estimated object edge lengths**")
                st.dataframe(
                    [
                        {
                            "Edge": f"P{i+1}–P{(i+1) % len(points_3d) + 1}",
                            "Length (calibration units)": round(float(value), 5),
                        }
                        for i, value in enumerate(edges)
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                if shape == "Rectangle":
                    width = (edges[0] + edges[2]) / 2.0
                    height = (edges[1] + edges[3]) / 2.0
                    width_col, height_col = st.columns(2)
                    width_col.metric("Estimated width (calibration units)", f"{width:.5f}")
                    height_col.metric("Estimated height / length (calibration units)", f"{height:.5f}")

            st.caption(
                "These are stereo-reconstructed dimensions in the ETH3D calibration scale. "
                "The depth Z values are shown explicitly before the object-size calculations."
            )
        except Exception as exc:
            st.error(f"Could not estimate object dimensions: {exc}")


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

    uploaded_zip = st.file_uploader(
        "Upload the ETH3D combined dataset ZIP",
        type=["zip"],
        key="p3_eth3d_zip",
        help="The ZIP must contain rgb/, rgb2/, calibration.txt, calibration2.txt, and extrinsics_1_2.txt.",
    )
    dataset_root = PROJECT_ROOT / "data" / "eth3d" / "sfm_lab_room_1"
    if uploaded_zip is not None:
        try:
            extracted = _safe_extract_uploaded_zip(uploaded_zip, "p3_eth3d_extracted")
            found_root = _find_eth3d_root(extracted)
            if found_root is None:
                st.error("This ZIP does not contain the expected ETH3D stereo folders and calibration files.")
                return
            dataset_root = found_root
            st.success("ETH3D dataset uploaded and its stereo files were found.")
        except Exception as exc:
            st.error(f"Could not extract the ETH3D ZIP: {exc}")
            return
    elif not dataset_root.exists():
        st.info("Upload the combined ETH3D dataset ZIP to use this demonstration.")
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



@st.cache_data(show_spinner=False)
def load_rgbd_frame(color_path: str, depth_path: str):
    """Load one synchronized RGB image and its raw depth image."""
    color = cv2.imread(color_path, cv2.IMREAD_COLOR)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if color is None:
        raise ValueError(f"Could not read color image: {color_path}")
    if depth is None:
        raise ValueError(f"Could not read depth image: {depth_path}")
    if depth.ndim == 3:
        depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(color, cv2.COLOR_BGR2RGB), depth


def depth_preview_from_raw(depth):
    """Create a display-only depth visualization without changing raw values."""
    values = depth.astype(np.float32)
    valid = np.isfinite(values) & (values > 0)
    preview = np.zeros(values.shape, dtype=np.uint8)
    if np.any(valid):
        low, high = np.percentile(values[valid], [2, 98])
        if high <= low:
            high = low + 1.0
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        preview[valid] = (scaled[valid] * 255).astype(np.uint8)
    return cv2.applyColorMap(preview, cv2.COLORMAP_TURBO)



def build_rgbd_multiframe_cloud(
    matched_pairs,
    frame_count: int,
    frame_step: int,
    stride: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
    min_depth_m: float,
    max_depth_m: float,
):
    """
    Estimate relative camera motion with ORB + depth-assisted PnP, then fuse
    sampled RGB-D points into the first selected camera coordinate system.

    This is an experimental visual-odometry estimate; drift and failed pairs
    are expected. The returned coordinates are metric only if depth_scale and
    the camera intrinsics match the dataset.
    """
    K = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    orb = cv2.ORB_create(nfeatures=3500, scaleFactor=1.2, nlevels=8)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    selected_indices = list(range(0, len(matched_pairs), frame_step))[:frame_count]
    if len(selected_indices) < 2:
        raise ValueError("Select at least two frames for multi-frame reconstruction.")

    camera_to_world = np.eye(4, dtype=np.float64)
    previous = None
    fused_points, fused_colors = [], []
    pair_stats = []
    accepted_frames = 0

    for sequence_position, frame_index in enumerate(selected_indices):
        color_path, depth_path = matched_pairs[frame_index]
        color_rgb, depth_raw = load_rgbd_frame(str(color_path), str(depth_path))
        gray = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2GRAY)

        keypoints, descriptors = orb.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < 20:
            pair_stats.append({
                "Frame": frame_index, "Matches": 0, "PnP inliers": 0,
                "Status": "Skipped — insufficient ORB features",
            })
            continue

        # Build this frame's sampled RGB-D cloud in its own camera coordinates.
        depth_range = depth_raw.astype(np.float32) / float(depth_scale)
        h, w = depth_raw.shape
        yy, xx = np.mgrid[0:h:stride, 0:w:stride]
        d_sample = depth_range[::stride, ::stride]
        rgb_sample = color_rgb[::stride, ::stride]
        x_ray = (xx.astype(np.float32) - float(cx)) / float(fx)
        y_ray = (yy.astype(np.float32) - float(cy)) / float(fy)
        ray_norm = np.sqrt(x_ray * x_ray + y_ray * y_ray + 1.0)
        valid_cloud = (
            np.isfinite(d_sample)
            & (d_sample >= float(min_depth_m))
            & (d_sample <= float(max_depth_m))
        )

        if previous is None:
            accepted = True
            inlier_count = 0
            match_count = 0
            status = "Reference frame"
        else:
            prev_gray, prev_depth, prev_keypoints, prev_descriptors, prev_index = previous
            knn = matcher.knnMatch(prev_descriptors, descriptors, k=2)
            good = [m for pair in knn if len(pair) == 2
                    for m, n in [pair] if m.distance < 0.75 * n.distance]

            object_points, image_points = [], []
            for match in good:
                kp_prev = prev_keypoints[match.queryIdx]
                kp_curr = keypoints[match.trainIdx]
                u = int(round(kp_prev.pt[0]))
                v = int(round(kp_prev.pt[1]))
                if not (0 <= u < prev_depth.shape[1] and 0 <= v < prev_depth.shape[0]):
                    continue
                raw_d = float(prev_depth[v, u])
                range_m = raw_d / float(depth_scale)
                if not np.isfinite(range_m) or range_m < min_depth_m or range_m > max_depth_m:
                    continue

                xr = (kp_prev.pt[0] - float(cx)) / float(fx)
                yr = (kp_prev.pt[1] - float(cy)) / float(fy)
                norm = np.sqrt(xr * xr + yr * yr + 1.0)
                point_3d = [
                    range_m * xr / norm,
                    range_m * yr / norm,
                    range_m / norm,
                ]
                object_points.append(point_3d)
                image_points.append(kp_curr.pt)

            match_count = len(object_points)
            accepted = False
            inlier_count = 0
            status = "Failed — insufficient 3D/2D matches"

            if match_count >= 8:
                obj = np.asarray(object_points, dtype=np.float32)
                img = np.asarray(image_points, dtype=np.float32)
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj,
                    img,
                    K,
                    None,
                    iterationsCount=2000,
                    reprojectionError=3.0,
                    confidence=0.999,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok and inliers is not None and len(inliers) >= 8:
                    R_prev_to_curr, _ = cv2.Rodrigues(rvec)
                    t_prev_to_curr = tvec.reshape(3)
                    # PnP maps previous-camera points into current-camera coordinates.
                    # Invert that transform to obtain current camera pose in previous coordinates.
                    R_curr_to_prev = R_prev_to_curr.T
                    t_curr_to_prev = -R_curr_to_prev @ t_prev_to_curr
                    step_pose = np.eye(4, dtype=np.float64)
                    step_pose[:3, :3] = R_curr_to_prev
                    step_pose[:3, 3] = t_curr_to_prev
                    camera_to_world = camera_to_world @ step_pose
                    inlier_count = int(len(inliers))
                    accepted = True
                    status = "Aligned"
                else:
                    status = "Failed — PnP did not find enough inliers"

            pair_stats.append({
                "Frame": frame_index,
                "Matches": match_count,
                "PnP inliers": inlier_count,
                "Status": status,
            })

        # Add this frame only if its pose is known (first frame or successful pair).
        if accepted:
            local_points = np.column_stack((
                d_sample[valid_cloud] * x_ray[valid_cloud] / ray_norm[valid_cloud],
                d_sample[valid_cloud] * y_ray[valid_cloud] / ray_norm[valid_cloud],
                d_sample[valid_cloud] / ray_norm[valid_cloud],
            ))
            local_colors = rgb_sample[valid_cloud].astype(np.uint8)
            world_points = (camera_to_world[:3, :3] @ local_points.T).T + camera_to_world[:3, 3]
            fused_points.append(world_points)
            fused_colors.append(local_colors)
            accepted_frames += 1

        # Advance the reference frame only when its pose is known. If PnP
        # fails for a pair, keep the last accepted reference so the next attempt
        # does not silently attach an unposed frame to the wrong world pose.
        if accepted:
            previous = (gray, depth_raw, keypoints, descriptors, frame_index)

    if not fused_points:
        raise RuntimeError("No frames could be reconstructed. Try a smaller frame step or check the camera settings.")

    return (
        np.vstack(fused_points),
        np.vstack(fused_colors),
        pair_stats,
        selected_indices,
        accepted_frames,
    )

def rgbd_living_room_tab():
    """Inspect the local Redwood/ICL-NUIM Living Room 1 RGB-D sequence."""
    st.subheader("Problem 3 — Living Room 1 RGB-D dataset")
    st.write(
        "Upload the `colors/` and `depth/` folders as two separate ZIP files. "
        "The app checks matching filenames and lets you inspect the raw depth values."
    )
    st.info(
        "The depth image is displayed with a normalized color map for visualization. "
        "The number sampled below is the original stored pixel value. We will confirm "
        "the dataset's depth scale before reporting distances in metres."
    )

    upload_col1, upload_col2 = st.columns(2)
    with upload_col1:
        colors_zip = st.file_uploader(
            "Upload Colors ZIP",
            type=["zip"],
            key="rgbd_colors_zip",
            help="ZIP should contain the colors/ folder and its JPG/JPEG frames.",
        )
    with upload_col2:
        depth_zip = st.file_uploader(
            "Upload Depth ZIP",
            type=["zip"],
            key="rgbd_depth_zip",
            help="ZIP should contain the depth/ folder and its PNG frames.",
        )

    if colors_zip is None or depth_zip is None:
        st.info(
            "Upload both files to begin: colors.zip and depth.zip. "
            "Each ZIP should contain its corresponding folder."
        )
        return

    try:
        colors_extracted = _safe_extract_uploaded_zip(colors_zip, "rgbd_colors_extracted")
        depth_extracted = _safe_extract_uploaded_zip(depth_zip, "rgbd_depth_extracted")
    except Exception as exc:
        st.error(f"Could not extract the RGB-D ZIP files: {exc}")
        return

    def find_image_folder(root: Path, folder_name: str, extensions: tuple[str, ...]) -> Path | None:
        candidates = [root, *[item for item in root.rglob("*") if item.is_dir()]]
        for candidate in candidates:
            named = candidate if candidate.name.lower() == folder_name else candidate / folder_name
            if named.is_dir() and any(file.is_file() and file.suffix.lower() in extensions for file in named.iterdir()):
                return named
        # Also accept ZIPs created from inside the folder, where image files are at the ZIP root.
        if any(file.is_file() and file.suffix.lower() in extensions for file in root.iterdir()):
            return root
        return None

    color_dir = find_image_folder(colors_extracted, "colors", (".jpg", ".jpeg"))
    depth_dir = find_image_folder(depth_extracted, "depth", (".png",))
    if color_dir is None or depth_dir is None:
        st.error(
            "Could not find the color JPG/JPEG frames or depth PNG frames. "
            "Check that colors.zip contains the colors folder and depth.zip contains the depth folder."
        )
        return

    color_files = sorted(color_dir.glob("*.jpg"))
    if not color_files:
        color_files = sorted(color_dir.glob("*.jpeg"))
    depth_files = sorted(depth_dir.glob("*.png"))

    if not color_files or not depth_files:
        st.error("No JPG color images or PNG depth images were found in the selected folders.")
        return

    depth_by_stem = {p.stem: p for p in depth_files}
    matched = [(p, depth_by_stem[p.stem]) for p in color_files if p.stem in depth_by_stem]

    info1, info2, info3 = st.columns(3)
    info1.metric("Color images", f"{len(color_files):,}")
    info2.metric("Depth images", f"{len(depth_files):,}")
    info3.metric("Matching pairs", f"{len(matched):,}")

    if not matched:
        st.error("No matching filenames were found between the colors and depth folders.")
        return

    if len(matched) != len(color_files) or len(matched) != len(depth_files):
        st.warning(
            "The folders do not contain exactly the same set of filenames. "
            f"The app found {len(matched)} matching pairs."
        )
    else:
        st.success("All color and depth filenames match.")

    frame_index = st.slider(
        "Select frame",
        min_value=0,
        max_value=len(matched) - 1,
        value=0,
        key="rgbd_livingroom_frame",
    )
    color_path, depth_path = matched[frame_index]

    try:
        color_rgb, depth = load_rgbd_frame(str(color_path), str(depth_path))
    except Exception as exc:
        st.error(f"Could not load this RGB-D pair: {exc}")
        return

    if color_rgb.shape[:2] != depth.shape[:2]:
        st.error(
            "The selected color and depth images have different dimensions: "
            f"{color_rgb.shape[1]}×{color_rgb.shape[0]} versus "
            f"{depth.shape[1]}×{depth.shape[0]}. They must be aligned before "
            "we can sample depth at color-image coordinates."
        )
        return

    col_rgb, col_depth = st.columns(2)
    with col_rgb:
        st.image(
            color_rgb,
            caption=f"Color image — {color_path.name}",
            use_container_width=True,
        )
    with col_depth:
        st.image(
            depth_preview_from_raw(depth),
            caption=f"Depth visualization — {depth_path.name}",
            use_container_width=True,
        )

    valid = np.isfinite(depth) & (depth > 0)
    if np.any(valid):
        dmin = float(np.min(depth[valid]))
        dmax = float(np.max(depth[valid]))
        dmedian = float(np.median(depth[valid]))
    else:
        dmin = dmax = dmedian = 0.0

    st.markdown("**Depth image information**")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Image size", f"{depth.shape[1]} × {depth.shape[0]}")
    d2.metric("Data type", str(depth.dtype))
    d3.metric("Smallest positive value", f"{dmin:.0f}")
    d4.metric("Median stored value", f"{dmedian:.0f}")
    st.caption(
        f"Stored depth range: {dmin:.0f} to {dmax:.0f}. "
        "These are raw file values, not metres until the encoding scale is confirmed."
    )

    st.markdown("**Inspect the depth at a pixel**")
    y_col, x_col = st.columns(2)
    with x_col:
        x = st.slider(
            "Pixel X (horizontal)",
            min_value=0,
            max_value=depth.shape[1] - 1,
            value=depth.shape[1] // 2,
            key="rgbd_pixel_x",
        )
    with y_col:
        y = st.slider(
            "Pixel Y (vertical)",
            min_value=0,
            max_value=depth.shape[0] - 1,
            value=depth.shape[0] // 2,
            key="rgbd_pixel_y",
        )

    raw_value = float(depth[y, x])
    if raw_value > 0 and np.isfinite(raw_value):
        st.metric("Raw depth value at selected pixel", f"{raw_value:.0f}")
    else:
        st.warning("This pixel has no valid positive depth value.")
    st.caption(
        "For this checkpoint, we are only verifying the RGB/depth pairing and raw values. "
        "Next we will confirm the depth encoding and camera intrinsics before converting "
        "pixels into 3D coordinates."
    )

    st.divider()
    st.markdown("### Build a 3D point cloud from this frame")
    st.write(
        "This creates a 3D point for each sampled depth pixel and colors it using "
        "the matching RGB pixel. It is a single-frame camera-coordinate point cloud, "
        "not yet a complete room reconstruction."
    )

    with st.expander("Camera and depth settings", expanded=False):
        st.caption(
            "Starting values for the 640 × 480 ICL-NUIM camera. "
            "These are dataset camera parameters, not values calibrated from your iPhone."
        )
        k1, k2, k3 = st.columns(3)
        fx = k1.number_input("fx (pixels)", min_value=1.0, value=481.2, step=0.1, key="rgbd_fx")
        fy = k2.number_input("fy (pixels)", min_value=1.0, value=480.0, step=0.1, key="rgbd_fy")
        depth_scale = k3.number_input(
            "Depth scale", min_value=1.0, value=1000.0, step=100.0,
            key="rgbd_depth_scale",
            help="Stored uint16 range is divided by this value to obtain metres."
        )
        k4, k5 = st.columns(2)
        cx = k4.number_input("cx (pixels)", min_value=0.0, value=319.5, step=0.5, key="rgbd_cx")
        cy = k5.number_input("cy (pixels)", min_value=0.0, value=239.5, step=0.5, key="rgbd_cy")

    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        stride = st.select_slider(
            "Point sampling step", options=[2, 3, 4, 6, 8, 10, 12],
            value=6, key="rgbd_pc_stride",
            help="A step of 6 keeps every sixth pixel in each direction to keep the preview responsive."
        )
    with pc2:
        min_depth_m = st.number_input(
            "Minimum depth (m)", min_value=0.0, value=0.2, step=0.1, key="rgbd_min_depth"
        )
    with pc3:
        max_depth_m = st.number_input(
            "Maximum depth (m)", min_value=0.1, value=6.0, step=0.5, key="rgbd_max_depth"
        )

    if st.button("Generate 3D point cloud", type="primary", key="rgbd_generate_cloud"):
        if max_depth_m <= min_depth_m:
            st.error("Maximum depth must be greater than minimum depth.")
        else:
            # ICL-NUIM depth pixels encode Euclidean range along the viewing ray,
            # not camera-axis Z. Convert the range to XYZ using the calibrated
            # pinhole ray direction. Redwood/Open3D uses depth_scale=1000 for
            # these uint16 depth images.
            ray_range_m = depth.astype(np.float32) / float(depth_scale)
            height, width = depth.shape
            yy, xx = np.mgrid[0:height:stride, 0:width:stride]
            sampled_depth = ray_range_m[::stride, ::stride]
            sampled_rgb = color_rgb[::stride, ::stride]

            x_ray = (xx.astype(np.float32) - float(cx)) / float(fx)
            y_ray = (yy.astype(np.float32) - float(cy)) / float(fy)
            ray_norm = np.sqrt(x_ray * x_ray + y_ray * y_ray + 1.0)

            valid = (
                np.isfinite(sampled_depth)
                & (sampled_depth >= float(min_depth_m))
                & (sampled_depth <= float(max_depth_m))
            )
            if not np.any(valid):
                st.error("No valid depth points remain. Check the depth scale and depth limits.")
            else:
                ranges = sampled_depth[valid]
                points_x = ranges * x_ray[valid] / ray_norm[valid]
                points_y = ranges * y_ray[valid] / ray_norm[valid]
                points_z = ranges / ray_norm[valid]
                points = np.column_stack((points_x, points_y, points_z))
                colors = sampled_rgb[valid].astype(np.uint8)

                st.success(f"Generated {len(points):,} 3D points from frame {frame_index:05d}.")
                st.caption(
                    "Coordinates are in metres in the camera coordinate system: "
                    "X points right, Y points down, and Z points forward."
                )

                try:
                    import plotly.graph_objects as go

                    fig = go.Figure(
                        data=[go.Scatter3d(
                            x=points[:, 0], y=points[:, 1], z=points[:, 2],
                            mode="markers",
                            marker=dict(
                                size=2,
                                color=[f"rgb({r},{g},{b})" for r, g, b in colors],
                                opacity=0.85,
                            ),
                            hovertemplate="X=%{x:.2f} m<br>Y=%{y:.2f} m<br>Z=%{z:.2f} m<extra></extra>",
                        )]
                    )
                    fig.update_layout(
                        title=f"Single-frame RGB-D point cloud — frame {frame_index:05d}",
                        scene=dict(
                            xaxis_title="X (m) — right",
                            yaxis_title="Y (m) — down",
                            zaxis_title="Z (m) — forward",
                            aspectmode="data",
                        ),
                        height=650,
                        margin=dict(l=0, r=0, t=45, b=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except ImportError:
                    st.warning(
                        "The 3D viewer needs Plotly. Add `plotly` to requirements.txt, "
                        "run `python -m pip install plotly`, and restart Streamlit."
                    )

                # Provide a portable colored PLY point cloud for later inspection.
                ply_lines = [
                    "ply",
                    "format ascii 1.0",
                    f"element vertex {len(points)}",
                    "property float x",
                    "property float y",
                    "property float z",
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                    "end_header",
                ]
                vertex_rows = [
                    f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}"
                    for p, c in zip(points, colors)
                ]
                ply_data = ("\n".join(ply_lines + vertex_rows) + "\n").encode("utf-8")
                st.download_button(
                    "Download this frame's colored point cloud (.ply)",
                    data=ply_data,
                    file_name=f"livingroom1_frame_{frame_index:05d}_pointcloud.ply",
                    mime="application/octet-stream",
                )


    st.divider()
    st.markdown("### Experimental multi-frame reconstruction")
    st.write(
        "This optional test estimates camera movement between selected RGB-D frames "
        "using ORB feature matches and depth-assisted PnP. It then aligns the sampled "
        "point clouds into the first frame's coordinate system."
    )
    st.warning(
        "This is visual odometry, not the dataset's ground-truth trajectory. "
        "Pose errors can accumulate (drift), and some frame pairs may fail. "
        "Treat the result as an experimental reconstruction until compared with "
        "the dataset's reference trajectory or geometry."
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        multi_frames = st.selectbox(
            "Number of frames", [3, 5, 8, 10, 15, 20], index=3, key="rgbd_multi_frames"
        )
    with m2:
        multi_step = st.selectbox(
            "Frame interval", [1, 2, 3, 5, 8, 10], index=3, key="rgbd_multi_step"
        )
    with m3:
        multi_stride = st.selectbox(
            "3D point sampling", [8, 10, 12, 16], index=2, key="rgbd_multi_stride"
        )

    if st.button("Reconstruct using multiple frames", type="primary", key="rgbd_multi_reconstruct"):
        if len(matched) < 2:
            st.error("At least two matching RGB-D frames are required.")
        else:
            with st.spinner("Estimating camera movement and combining point clouds..."):
                try:
                    merged_points, merged_colors, pose_stats, used_indices, accepted_count = (
                        build_rgbd_multiframe_cloud(
                            matched_pairs=matched,
                            frame_count=int(multi_frames),
                            frame_step=int(multi_step),
                            stride=int(multi_stride),
                            fx=float(fx),
                            fy=float(fy),
                            cx=float(cx),
                            cy=float(cy),
                            depth_scale=float(depth_scale),
                            min_depth_m=float(min_depth_m),
                            max_depth_m=float(max_depth_m),
                        )
                    )
                    st.success(
                        f"Combined {len(merged_points):,} points from "
                        f"{accepted_count} successfully aligned frames."
                    )

                    # Preliminary observed-scene bounds. These are not room
                    # dimensions because the cloud may include furniture,
                    # incomplete wall coverage, and visual-odometry drift.
                    xyz_min = np.min(merged_points, axis=0)
                    xyz_max = np.max(merged_points, axis=0)
                    xyz_span = xyz_max - xyz_min
                    st.markdown("#### Preliminary 3D scene bounds")
                    st.caption(
                        "These are the coordinate extents of the points currently visible "
                        "in the fused cloud. They are NOT yet the room's length, width, "
                        "or height; furniture and incomplete coverage can affect them."
                    )
                    bounds_table = [
                        {
                            "Axis": "X (left/right)",
                            "Minimum (m)": float(xyz_min[0]),
                            "Maximum (m)": float(xyz_max[0]),
                            "Observed span (m)": float(xyz_span[0]),
                        },
                        {
                            "Axis": "Y (up/down)",
                            "Minimum (m)": float(xyz_min[1]),
                            "Maximum (m)": float(xyz_max[1]),
                            "Observed span (m)": float(xyz_span[1]),
                        },
                        {
                            "Axis": "Z (depth)",
                            "Minimum (m)": float(xyz_min[2]),
                            "Maximum (m)": float(xyz_max[2]),
                            "Observed span (m)": float(xyz_span[2]),
                        },
                    ]
                    st.dataframe(bounds_table, use_container_width=True, hide_index=True)

                    st.caption(
                        "All points are expressed in the first accepted camera frame. "
                        "The estimated trajectory is relative; inspect alignment quality "
                        "before using this as a room measurement."
                    )
                    st.dataframe(pose_stats, use_container_width=True, hide_index=True)

                    import plotly.graph_objects as go
                    fig_multi = go.Figure(
                        data=[go.Scatter3d(
                            x=merged_points[:, 0],
                            y=merged_points[:, 1],
                            z=merged_points[:, 2],
                            mode="markers",
                            marker=dict(
                                size=1.5,
                                color=[
                                    f"rgb({int(c[0])},{int(c[1])},{int(c[2])})"
                                    for c in merged_colors
                                ],
                                opacity=0.8,
                            ),
                            hovertemplate="X=%{x:.2f} m<br>Y=%{y:.2f} m<br>Z=%{z:.2f} m<extra></extra>",
                        )]
                    )
                    fig_multi.update_layout(
                        title="Experimental multi-frame RGB-D reconstruction",
                        scene=dict(
                            xaxis_title="X (m)",
                            yaxis_title="Y (m)",
                            zaxis_title="Z (m)",
                            aspectmode="data",
                        ),
                        height=700,
                        margin=dict(l=0, r=0, t=45, b=0),
                    )
                    st.plotly_chart(fig_multi, use_container_width=True)

                    ply_header = [
                        "ply", "format ascii 1.0",
                        f"element vertex {len(merged_points)}",
                        "property float x", "property float y", "property float z",
                        "property uchar red", "property uchar green", "property uchar blue",
                        "end_header",
                    ]
                    ply_vertices = [
                        f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                        f"{int(c[0])} {int(c[1])} {int(c[2])}"
                        for p, c in zip(merged_points, merged_colors)
                    ]
                    st.download_button(
                        "Download multi-frame reconstruction (.ply)",
                        data=("\n".join(ply_header + ply_vertices) + "\n").encode("utf-8"),
                        file_name="livingroom1_multiframe_experimental.ply",
                        mime="application/octet-stream",
                    )
                except Exception as exc:
                    st.error(f"Multi-frame reconstruction could not complete: {exc}")


def main():
    st.title("CSC 8830 — Assignment 7")
    st.caption("Problem 1: calibrated-stereo object measurement | Problem 3: room dimensions from video/RGB-D")

    calibration, cal_name = get_calibration()
    if calibration is None:
        st.sidebar.warning("No fixed-rig stereo calibration loaded.")
        st.sidebar.markdown(
            "For simultaneous calibrated stereo, place matching checkerboard image pairs in "
            "`calibration/stereo_left/` and `calibration/stereo_right/`, then run "
            "`python src/calibrate_stereo.py`."
        )
    else:
        st.sidebar.success(f"Loaded: {cal_name}")
        st.sidebar.write(f"Image size: {calibration.image_size[0]} × {calibration.image_size[1]}")
        st.sidebar.write(f"Estimated baseline: {calibration.baseline_mm:.2f} mm")

    # Problem 2 is a handwritten derivation in the report, not an application tab.
    problem1_tab, problem3_tab = st.tabs([
        "Problem 1 — Object Size",
        "Problem 3 — Room Dimensions",
    ])

    with problem1_tab:
        p1_mode = st.selectbox(
            "Choose the Problem 1 demonstration",
            [
                "ETH3D — synchronized calibrated stereo demonstration",
                "Calibrated stereo — upload your own fixed-rig pair",
                "Module 6 — supplementary sequential-view demonstration",
            ],
            key="problem1_mode",
        )
        if p1_mode == "ETH3D — synchronized calibrated stereo demonstration":
            eth3d_object_measurement_demo()
        elif p1_mode == "Calibrated stereo — upload your own fixed-rig pair":
            if calibration is None:
                st.info(
                    "This option requires your own fixed-rig stereo calibration file "
                    "and synchronized left/right images."
                )
            else:
                object_measurement_tab(calibration)
        else:
            st.warning(
                "This is supplementary evidence only: the two views were captured "
                "sequentially with one moving camera, not simultaneously with a fixed "
                "stereo rig. Do not present it as the required calibrated-stereo experiment."
            )
            module6_sequential_demo_tab()

    with problem3_tab:
        p3_mode = st.selectbox(
            "Choose the room-measurement data source",
            [
                "Living Room RGB-D dataset",
                "Upload synchronized stereo videos",
                "ETH3D stereo sequence (laboratory scene)",
            ],
            key="problem3_mode",
        )
        if p3_mode == "Living Room RGB-D dataset":
            st.info(
                "This dataset provides color and depth frames from a furnished living-room "
                "scene. The current workflow demonstrates depth inspection and 3D point-cloud "
                "reconstruction; its displayed point-cloud bounds are not yet verified room "
                "length, width, and height measurements."
            )
            rgbd_living_room_tab()
        elif p3_mode == "Upload synchronized stereo videos":
            if calibration is None:
                st.info(
                    "This workflow requires synchronized videos from a fixed stereo camera "
                    "pair and a matching stereo calibration file."
                )
            else:
                room_measurement_tab(calibration)
        else:
            st.warning(
                "ETH3D is a laboratory-room sequence, not a residential-house recording. "
                "It demonstrates calibrated stereo depth, but its output should not be "
                "reported as verified house dimensions without an independent metric reference."
            )
            eth3d_room_sequence_tab()

    st.divider()
    st.caption(
        "Problem 1 uses calibrated stereo for the required object-size method. "
        "Problem 2 is submitted as a handwritten derivation. "
        "Problem 3 uses room video/RGB-D data; report only dimensions supported by "
        "the available metric calibration and validation."
    )


if __name__ == "__main__":
    main()
