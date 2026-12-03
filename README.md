# CSC 8830 — Assignment 7

**Project:** Calibrated Stereo Object Measurement and Room Dimension Estimation  
**Language:** Python  
**Core libraries:** OpenCV, NumPy, Streamlit

This project is organized around the three questions in Assignment 7. Problems 1 and 3 are implemented as a browser application. Problem 2 is a handwritten derivation; see the guide in `docs/` and write the derivation by hand before scanning it into the final report.

## Current status

- [x] Read Assignment 7 and identify its three deliverables.
- [x] Preserve selected Module 2 and Module 6 reference materials.
- [x] Implement paired-camera checkerboard stereo calibration.
- [x] Implement stereo rectification, disparity, 3-D reprojection, and edge measurements.
- [x] Create the Streamlit tabs for fixed-rig object-size and room-size estimation.
- [x] Integrate the ETH3D `sfm_lab_room_1` synchronized stereo sequence into the Problem 3 application.
- [x] Rectify an ETH3D stereo pair and verify positive-disparity, positive-depth reconstruction.
- [x] Add a Module 6 sequential-view demonstration tab for the confirmed Grand Eats banner selection.
- [x] Prepare a handwritten derivation guide for uncalibrated stereo.
- [x] Run a preliminary A4 metric multi-view reconstruction check using the existing Module 6 images.
- [ ] Capture paired checkerboard calibration images from the actual stereo rig.
- [ ] Generate `calibration/stereo_calibration.npz` from those images.
- [ ] Capture a left/right object pair and validate dimensions against a physical ruler/caliper.
- [ ] Select and triangulate suitable floor/ceiling corners in the ETH3D sequence; confirm whether this scene is suitable for the requested room-dimension demonstration.
- [ ] Obtain independent metric room dimensions or a verified unit conversion before reporting measurements in metres or claiming accuracy.
- [ ] Capture synchronized left/right residential-room videos (recommended if the instructor expects a house rather than a laboratory scene).
- [ ] Record the working web application and complete the final report.

The Streamlit app now includes the existing Module 6 Grand Eats banner demonstration, the fixed-rig object workflow, the upload-based room workflow, and an ETH3D synchronized stereo-sequence tab. The ETH3D processing pipeline was tested on a sample frame; it demonstrates rectification and depth estimation, but the dataset does not provide independent room dimensions and may not show all eight room corners together. The fixed-rig Problem 1 workflow still needs paired calibration images. No independent object-size or room-dimension accuracy results are claimed yet.

## 1. Project structure

```text
CSC8830_Assignment7/
├── app/
│   └── app.py
├── calibration/
│   ├── stereo_left/       # paired left checkerboard images go here
│   └── stereo_right/      # matching right checkerboard images go here
├── data/
│   ├── object_pairs/      # object left/right test images (optional archive)
│   ├── room_videos/       # left/right room video archive (optional)
│   └── eth3d/sfm_lab_room_1/ # included synchronized stereo sequence (ignored by Git)
├── docs/
│   ├── data_collection_guide.md
│   ├── module6_metric_reconstruction_validation.md
│   ├── module_reuse_assessment.md
│   └── problem2_uncalibrated_stereo_handwritten_guide.md
├── references/
│   ├── module2/           # selected original Module 2 files, unchanged
│   └── module6/           # selected original Module 6 files/results, unchanged
├── src/
│   ├── calibrate_stereo.py
│   ├── eth3d_stereo.py
│   ├── prepare_eth3d_dataset.py
│   ├── room_measurement.py
│   ├── stereo_geometry.py
│   ├── validate_eth3d_stereo.py
│   └── validate_module6_metric_stereo.py
├── tests/
├── requirements.txt
└── README.md
```

## 2. Install

Open PowerShell in the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Calibrate the stereo rig (required before the application)

### Capture paired calibration images

Use a fixed stereo pair. Both cameras must see the same checkerboard pose for every pair. Use matching filenames in the two folders. The default target is 5 × 8 INNER corners with 30 mm squares, matching the specification recorded in the Module 2 report. Verify the physical board before running the script.

Example:

```text
calibration/
├── stereo_left/
│   ├── pair_001.jpg
│   ├── pair_002.jpg
│   └── ...
└── stereo_right/
    ├── pair_001.jpg
    ├── pair_002.jpg
    └── ...
```

Run the calibration from the project root:

```powershell
python src\calibrate_stereo.py --left-dir calibration\stereo_left --right-dir calibration\stereo_right --cols 5 --rows 8 --square-mm 30
```

The script saves:

- `calibration/stereo_calibration.npz` — intrinsic matrices, distortion coefficients, relative rotation/translation, rectification matrices, projection matrices, and `Q`.
- `calibration/stereo_calibration.json` — readable calibration summary and diagnostics.

The checkerboard's square size determines the units. With `--square-mm 30`, the reconstructed 3-D coordinates are in millimeters. The old Module 2 calibration file is a single-camera calibration and cannot replace this stereo calibration.

## 4. Run the web application

Run the application from the project root:

```powershell
streamlit run app\app.py
```

The ETH3D sequence tab uses its included dataset and calibration, so it works without your own rig calibration. The fixed-rig Problem 1 tab and upload-based Problem 3 tab still require `calibration/stereo_calibration.npz`, created with `src/calibrate_stereo.py` or uploaded in the sidebar.

### Problem 1 — Object dimensions

The app has two separate Problem 1 tabs:

- **Module 6 demonstration:** Displays the already processed Grand Eats banner panel in sequential Views 1 and 2, including the annotated corners, estimated edge lengths, corner depths, reprojection errors, and downloadable result files. This is a sequential calibrated multi-view demonstration, not simultaneous fixed-rig stereo.
- **Fixed-rig stereo:** Runs the stereo workflow described below after a fixed-rig stereo calibration file has been created.

For the fixed-rig workflow:

1. Upload a synchronized left/right image pair from the calibrated rig.
2. The app rectifies both images and calculates a disparity map using OpenCV StereoSGBM.
3. Select the object boundary points on the rectified left image.
   - Rectangle: click four corners clockwise.
   - Circle: click two opposite points across the diameter.
   - Polygon: click the visible vertices in order.
4. The app samples local median disparity, reprojects each selected pixel into 3-D using `Q`, and measures Euclidean edge lengths.
5. Compare the result with an independent ruler/caliper measurement before reporting accuracy.

### Problem 3 — Room dimensions from videos

The application includes two Problem 3 routes:

**A. ETH3D synchronized stereo sequence (ready to explore)**

- The project ZIP includes the combined `sfm_lab_room_1` dataset under `data/eth3d/`.
- The sequence contains 263 timestamp-matched stereo image pairs. The `sfm_` sequences run at approximately 13.6 Hz.
- Camera 2 (`rgb2/`) is treated as the left view and camera 1 (`rgb/`) as the right view. This order matches the direction of the supplied `extrinsics_1_2.txt` transform and produces positive left-view disparity with OpenCV.
- The camera streams have slightly different dimensions. The application centre-crops camera 1 to camera 2's 741 × 460 image size and adjusts the principal point before rectification.
- The images are already undistorted pinhole images, but are not stereo-rectified. The application rectifies them before StereoSGBM disparity and depth calculation.
- Select a timestamp/frame, inspect the rectified images and disparity/depth previews, then (only if all eight corners are visible and have reliable disparity) select `F1–F4` floor corners followed by `C1–C4` ceiling corners.
- The stereo translation norm is approximately 0.08991 in the unit of the provided extrinsics. The ETH3D SLAM file-format documentation describes the transform but does not explicitly state its length unit. By default, the app reports dimensions in **calibration units**, not metres. Enter a metres-per-calibration-unit conversion only when independently verified.
- ETH3D describes `sfm_lab_room_1` as a cluttered laboratory-room sequence. It is not a residential-house sequence and does not provide independently measured room width, length, or height. The app's measurements are therefore a method demonstration until independently validated.

**B. Upload your own synchronized stereo videos**

1. Upload synchronized left and right room videos from the same rigid stereo rig.
2. Select a frame where the required room corners are visible in both views.
3. Adjust the right-video frame offset only if recording start times differ.
4. Select eight points on the rectified left frame in this order: `F1–F4` for the four floor corners clockwise, followed by `C1–C4` for the ceiling corners directly above them.
5. The app triangulates the points and estimates width, length, height, and approximate volume assuming a rectangular room.
6. Validate each dimension against a tape-measure reference.

The ETH3D setup can also be repeated manually from a separate archive using:

```powershell
python src\prepare_eth3d_dataset.py "C:\path\to\eth3d_sfm_lab_room_1_combined.zip"
```

## 5. Problem 2 — Uncalibrated stereo derivation

The professor specifically requires a handwritten derivation. Read:

`docs/problem2_uncalibrated_stereo_handwritten_guide.md`

The guide follows the linked First Principles of Computer Vision lecture: known intrinsics, unknown relative extrinsics, epipolar constraint, fundamental matrix, essential matrix, pose recovery, triangulation, and metric scale. Write the derivation yourself by hand and scan it. Include the scale-reference step because translation recovered from the essential matrix is only known up to magnitude unless a metric baseline or known object length is supplied.

## 6. Preliminary reuse test — Module 6 A4 metric multi-view reconstruction

The existing four Module 6 images were tested as sequential calibrated views of the same static A4 sheet. The user confirmed that the sheet is A4, and the photographed corner order is treated as landscape (297 × 210 mm). The diagnostic script:

```powershell
python src\validate_module6_metric_stereo.py
```

It uses SIFT/RANSAC feature correspondences on the A4 plane, estimates camera intrinsics and per-view poses from the known metric sheet, checks held-out views, and triangulates points between Views 1 and 2. The run produced a 0.755 px calibration RMS, 99.29 mm estimated View 1–View 2 baseline, median View 1 depth of 345.01 mm, and mean triangulation reprojection errors of 0.200 px and 0.181 px in the two views. The median absolute distance of reconstructed points from the known A4 plane was 0.784 mm. The leave-one-view-out mean reprojection checks were 1.240 px, 1.206 px, and 0.903 px for held-out Views 2, 3, and 4, respectively.

Detailed results and limitations are in `docs/module6_metric_reconstruction_validation.md`. This is a promising **sequential multi-view proof of concept**, not a simultaneous fixed stereo-rig experiment and not yet an independent object-size accuracy test. Confirm that the instructor accepts sequential calibrated views before treating it as the final Problem 1 capture method.

## 7. Tests

Run:

```powershell
python -m pytest -q
```

The unit tests use a synthetic rectified stereo geometry to verify 3-D depth recovery and edge-length calculations. They do not replace real stereo calibration or physical validation.

## 8. Notes on previous coursework

- Module 2 is the main source for the camera model, calibration experience, and 2-D measurement workflow. Its saved calibration contains one camera's `K` and distortion coefficients only; it is not a stereo rig calibration.
- Module 6 contributes SIFT matching, RANSAC homographies, camera-pose concepts, and multi-view visualization. Its uploaded relative SfM translation file explicitly reports arbitrary scale, so those relative camera positions should not be treated as physical room dimensions.
- Original files copied into `references/` are retained unchanged. Assignment 7 code is separate.

## 9. Important limitations

- Stereo depth quality depends on good texture, overlap, correct camera order, stable calibration, and valid left/right correspondence.
- Plain walls, reflective surfaces, repeated patterns, occlusion, and motion blur can produce invalid disparity.
- The room application assumes a roughly rectangular room and that all eight selected corners are visible and triangulatable in one selected stereo frame.
- A single-camera walkthrough does not provide metric stereo depth by itself. Sequential views can support metric multi-view reconstruction when camera intrinsics, relative poses, and a metric scale reference are established, but this is not the same as a fixed simultaneous stereo rig. Problem 3 still needs paired stereo video or a separately justified metric reconstruction method.
- Record measured ground truth and errors; do not report illustrative or failed values as final results.


## 7. Streamlit Cloud uploads

The cloud version does not rely on folders from a developer's computer. Use the in-app upload controls:

- **ETH3D:** upload the combined dataset ZIP. It must contain `rgb/`, `rgb2/`, `calibration.txt`, `calibration2.txt`, and `extrinsics_1_2.txt` in one folder (a parent folder inside the ZIP is acceptable).
- **Living Room RGB-D:** upload a ZIP containing matching `colors/` and `depth/` folders.
- **Fixed-rig stereo:** upload the stereo calibration `.npz` in the sidebar, then upload the synchronized left and right images or videos in the relevant workflow.

The ZIP upload handler checks archive paths and limits extracted content to 2 GB. Streamlit Cloud's upload-size and memory limits may be lower than that application-side extraction limit; if a dataset ZIP is too large, use a smaller dataset archive or run the application locally.

For deployment, `opencv-python-headless` is used instead of `opencv-python` because Streamlit Cloud is a headless Linux environment. Plotly is included for interactive 3-D point-cloud visualizations.
