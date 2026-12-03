
# CSC 8830 — Assignment 7

**Project:** Calibrated Stereo Object Measurement and 3D Room Reconstruction  
**Language:** Python  
**Core libraries:** OpenCV, NumPy, Streamlit, Plotly

**GitHub Repository:** https://github.com/Olumide1996/CSC8830_Assignment7  
**Live Application:** https://csc8830-assignment7-olumide.streamlit.app

This project addresses the three problems in Assignment 7:

1. Calibrated stereo vision for object-size estimation.
2. Mathematical derivation of uncalibrated stereo vision.
3. Room reconstruction and dimension estimation using stereo/RGB-D data.

Problems 1 and 3 are implemented in a Streamlit web application. Problem 2 is completed as a handwritten mathematical derivation, as required by the assignment.

---

## 1. Project Status

| Problem | Implementation | Status |
|---|---|---|
| Problem 1 | Calibrated stereo object-size estimation | Tested |
| Problem 2 | Uncalibrated stereo mathematical derivation | Handwritten derivation prepared |
| Problem 3 | RGB-D reconstruction and stereo-based room measurement workflows | Tested |

### Implementation and testing notes

- Implemented stereo calibration, rectification, disparity estimation, and 3D reprojection.
- Added object measurement for rectangles, circles, and polygons.
- Integrated an ETH3D synchronized stereo dataset workflow.
- Added RGB-D uploads using separate color and depth ZIP archives.
- Implemented multi-frame point-cloud reconstruction.
- Tested the deployed Streamlit application using uploaded datasets.
- Prepared documentation and a handwritten derivation guide.

**Measurement limitation:** Successful reconstruction does not automatically establish physical measurement accuracy. The point-cloud dimensions must be independently checked against actual room measurements before being reported as verified room dimensions.

---

## 2. Project Structure

```text
CSC8830_Assignment7/
├── app/
│   └── app.py
├── calibration/
│   ├── stereo_left/
│   └── stereo_right/
├── data/
│   ├── object_pairs/
│   ├── room_videos/
│   └── eth3d/
├── docs/
│   ├── data_collection_guide.md
│   ├── module6_metric_reconstruction_validation.md
│   ├── module_reuse_assessment.md
│   └── problem2_uncalibrated_stereo_handwritten_guide.md
├── references/
│   ├── module2/
│   └── module6/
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

Some datasets and calibration inputs are excluded from GitHub because of their size or local configuration requirements. They can be supplied through the application's upload controls.

---

## 3. Installation

Open PowerShell in the project root.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Run the Application

From the project root:

```powershell
streamlit run app\app.py
```

The application opens in your browser.

The deployed application is also available here:

https://csc8830-assignment7-olumide.streamlit.app

---

## 5. Problem 1 — Calibrated Stereo Object-Size Estimation

The first problem implements object-size estimation using calibrated stereo images.

### Workflow

1. Upload a synchronized left and right stereo image pair or the supported ETH3D dataset archive.
2. Rectify the stereo images.
3. Calculate the disparity map using OpenCV StereoSGBM.
4. Select the object boundary points on the rectified left image.
5. Estimate depth using stereo geometry.
6. Reproject selected image points into 3D.
7. Calculate object dimensions from the reconstructed coordinates.

Supported object shapes:

- Rectangle: select four corners.
- Circle: select two opposite points across the diameter.
- Polygon: select the visible vertices in order.

The system estimates depth before calculating the object's dimensions.

### Stereo calibration

For a separate fixed stereo camera rig, paired checkerboard images can be used to generate the calibration file.

Place matching images in:

```text
calibration/
├── stereo_left/
└── stereo_right/
```

Run:

```powershell
python src\calibrate_stereo.py --left-dir calibration\stereo_left --right-dir calibration\stereo_right --cols 5 --rows 8 --square-mm 30
```

The script generates:

- `calibration/stereo_calibration.npz`
- `calibration/stereo_calibration.json`

The checkerboard square size determines the resulting measurement units.

### ETH3D dataset workflow

The application also supports the synchronized ETH3D `sfm_lab_room_1` dataset.

The combined dataset archive should contain:

```text
sfm_lab_room_1/
├── rgb/
├── rgb2/
├── calibration.txt
├── calibration2.txt
├── extrinsics_1_2.txt
├── groundtruth.txt
└── rgb.txt
```

Upload the combined ZIP through the application's ETH3D dataset upload control.

The object-selection and measurement workflow was tested successfully using the deployed application.

---

## 6. Problem 2 — Uncalibrated Stereo Derivation

Problem 2 is presented as a handwritten mathematical derivation rather than a software implementation.

The derivation guide is available at:

`docs/problem2_uncalibrated_stereo_handwritten_guide.md`

The derivation covers:

1. Camera projection and image formation.
2. Epipolar geometry.
3. The epipolar constraint.
4. Fundamental matrix estimation.
5. Essential matrix estimation.
6. Relative camera pose recovery.
7. Triangulation and 3D reconstruction.
8. Metric scale recovery.

An important consideration is that translation recovered from the essential matrix is known only up to scale. A known baseline or another metric reference is required to recover absolute dimensions.

The handwritten derivation should be included in the final assignment report.

---

## 7. Problem 3 — Room Reconstruction and Dimension Estimation

Problem 3 explores room reconstruction using stereo and RGB-D data.

The application provides workflows for reconstructing 3D information from uploaded data.

### A. ETH3D synchronized stereo sequence

The project includes support for the ETH3D `sfm_lab_room_1` sequence.

The sequence contains 263 timestamp-matched stereo image pairs.

The workflow includes:

- Stereo image loading and synchronization.
- Image rectification.
- Disparity estimation.
- Depth calculation.
- Selection of room reference points.
- 3D reconstruction and dimension estimation.

ETH3D is a laboratory-room sequence. Its measurements should not be treated as independently verified residential room dimensions.

### B. RGB-D multi-frame reconstruction

The application also supports separate uploads for:

- Color images (`colors.zip`)
- Depth images (`depth.zip`)

The workflow aligns the color and depth frames and reconstructs 3D points across multiple frames.

The deployed application was tested with uploaded RGB-D data.

One test produced:

- 10 aligned frames.
- 21,481 combined 3D points.
- X-axis observed span: approximately 2.9661 m.
- Y-axis observed span: approximately 1.5252 m.
- Z-axis observed span: approximately 1.7814 m.

These values represent preliminary point-cloud bounds. They are not independently verified room width, length, or height measurements.

For a final physical room-dimension claim, the reconstructed dimensions should be compared with tape-measure measurements or another reliable ground-truth reference.

---

## 8. Previous Coursework Integration

This project builds on concepts and selected resources from earlier coursework.

### Module 2 — Camera Calibration and 2D Measurement

Module 2 provides background on camera calibration, intrinsic parameters, distortion correction, and image-based measurement.

Its original single-camera calibration is not a substitute for stereo calibration.

### Module 6 — Optical Flow and Structure from Motion

Module 6 contributes feature matching, SIFT, RANSAC, homography estimation, camera-pose concepts, and multi-view reconstruction.

A preliminary metric multi-view reconstruction test was also performed using the existing Module 6 images and a known A4 reference sheet.

The test produced:

- Calibration RMS: 0.755 pixels.
- Estimated View 1–View 2 baseline: 99.29 mm.
- Median View 1 depth: 345.01 mm.
- Median absolute distance from the reconstructed points to the known A4 plane: 0.784 mm.

These results demonstrate a sequential multi-view proof of concept, not a simultaneous fixed stereo-rig experiment.

Additional details are available in:

`docs/module6_metric_reconstruction_validation.md`

---

## 9. Running Tests

Run the test suite from the project root:

```powershell
python -m pytest -q
```

The unit tests include synthetic stereo geometry checks for depth recovery and edge-length calculations.

These tests do not replace real-world calibration or physical measurement validation.

---

## 10. Streamlit Cloud Upload Instructions

The deployed application supports uploaded datasets rather than depending on local computer directories.

Depending on the workflow, upload:

| Workflow | Required input |
|---|---|
| ETH3D stereo | Combined ETH3D dataset ZIP |
| RGB-D reconstruction | Separate colors ZIP and depth ZIP |
| Fixed-rig stereo | Calibration NPZ and synchronized stereo images/videos |

The ETH3D ZIP should contain the `rgb/`, `rgb2/`, `calibration.txt`, `calibration2.txt`, and `extrinsics_1_2.txt` files.

The RGB-D workflow requires matching color and depth frame archives.

The application uses `opencv-python-headless` for compatibility with Streamlit Cloud's headless Linux environment.

---

## 11. Important Limitations

- Stereo depth estimation depends on accurate calibration, image quality, texture, and reliable correspondence between the two views.
- Reflective surfaces, plain walls, occlusion, and motion blur can affect disparity quality.
- Room reconstruction assumes suitable visible reference points and reliable depth information.
- RGB-D point-cloud bounds should not be treated as verified physical room dimensions without independent validation.
- The ETH3D laboratory sequence is not a residential-room dataset.
- Sequential multi-view reconstruction is different from simultaneous fixed-rig stereo.
- Metric accuracy should be reported only when supported by an independent physical reference.

---

## 12. Final Deliverables

The project deliverables include:

- Source code and application files.
- GitHub repository.
- Deployed Streamlit application.
- Problem 2 handwritten derivation.
- Assignment report.
- Application demonstration recording.

**Repository:** https://github.com/Olumide1996/CSC8830_Assignment7

**Application:** https://csc8830-assignment7-olumide.streamlit.app
