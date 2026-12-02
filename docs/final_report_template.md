# CSc 8830 — Assignment 7 Technical Report

**Student:** Olumide Adebisi  
**Course:** CSc 8830 — Advanced Computer Vision  
**Semester:** Fall 2026  
**GitHub repository:** [Insert public Assignment 7 repository URL]  
**Web application:** [Insert deployed Streamlit URL]

> Complete every result table from the actual stereo captures. Do not copy placeholder/example values into the report. The handwritten Problem 2 derivation must be scanned and embedded in the final PDF.

## 1. Introduction and objectives

Briefly state that the work addresses (1) object-size estimation using calibrated stereo, (2) handwritten derivation of uncalibrated stereo, and (3) room-dimension estimation from stereo video.

## 2. System overview

Describe the two-camera rig, camera order, baseline, image resolution, frame rate, chessboard configuration, and the Python/OpenCV/Streamlit software components.

### 2.1 Camera calibration and stereo setup

| Calibration item | Measured result |
|---|---:|
| Checkerboard inner corners | [cols × rows] |
| Square size | [mm] |
| Paired calibration images captured | [n] |
| Valid paired images | [n] |
| Left camera calibration RMS | [px] |
| Right camera calibration RMS | [px] |
| Stereo calibration RMS | [px] |
| Baseline magnitude | [mm] |
| Image resolution | [width × height] |

Include the left/right calibration photographs, detected corner overlays, camera matrices, distortion coefficients, relative rotation and translation, and rectification result.

## 3. Problem 1 — Object-size estimation using calibrated stereo

### 3.1 Method

Explain stereo calibration, epipolar rectification, feature correspondence/disparity using StereoSGBM, depth recovery by the reprojection matrix \(Q\), and 3-D Euclidean distance between selected object vertices.

For rectified parallel stereo, the simplified relation is \(Z=f_xB/d\), where \(B\) is the calibrated baseline and \(d\) is horizontal disparity. The application uses the general rectified reprojection matrix \(Q\) to recover \((X,Y,Z)\).

### 3.2 Object and image acquisition

- Object shape/type: [rectangular / circular / polygon]
- Physical reference measurements: [dimensions and measurement tool]
- Left image: [filename]
- Right image: [filename]
- Stereo pair resolution: [pixels]

Insert the original image pair, rectified pair, disparity map, selected vertices, and annotated 3-D result.

### 3.3 Results and validation

| Dimension | Physical reference | Estimated stereo value | Absolute error | Absolute percentage error |
|---|---:|---:|---:|---:|
| Width / edge 1 | [mm] | [mm] | [mm] | [%] |
| Height / edge 2 | [mm] | [mm] | [mm] | [%] |
| Additional edge (if polygon) | [mm] | [mm] | [mm] | [%] |

Discuss disparity quality, clicking precision, calibration residuals, object texture, occlusion, and any measurement limitations.

## 4. Problem 2 — Uncalibrated stereo derivation

Insert the scanned handwritten derivation here. Include the definition of the camera intrinsics, epipolar constraint, estimation of \(F\), relation \(E=K_l^TFK_r\), SVD recovery of relative pose, triangulation, cheirality, metric scale reference, and edge-length equations.

## 5. Problem 3 — Room dimensions from stereo videos

### 5.1 Video / stereo-sequence setup

For the ETH3D demonstration:

- Dataset: ETH3D `sfm_lab_room_1` (263 timestamp-matched pairs)
- Approximate frame rate: 13.6 Hz (ETH3D `sfm_` sequence)
- Original camera 1 resolution: 743 × 465 pixels
- Original camera 2 resolution: 741 × 460 pixels
- Processed common resolution: 741 × 460 pixels
- Left view: camera 2 (`rgb2/`); right view: camera 1 (`rgb/`)
- Selected frame index and timestamp: [frame / timestamp]
- Stereo baseline magnitude: [0.08991038 calibration units; confirm unit before converting]

Insert the selected original stereo pair, rectified left/right frames, disparity and depth visualizations, and any selected corners. Explain that the sequence shows a cluttered laboratory room rather than a residential room, and that the ETH3D sequence does not provide independently measured room dimensions. Do not claim measurement accuracy without external ground truth.

If the instructor requires a residential room and a physical accuracy check, add a separate synchronized residential-room stereo capture:

- Left video: [filename]
- Right video: [filename]
- Frame rate: [fps]
- Resolution: [pixels]
- Synchronization/frame offset: [frames]
- Ground-truth measurement method: [tape measure / laser measure]

### 5.2 Room measurement results

| Dimension | Tape-measure reference | Estimated stereo value | Absolute error | Absolute percentage error |
|---|---:|---:|---:|---:|
| Width | [m] | [m] | [m] | [%] |
| Length | [m] | [m] | [m] | [%] |
| Height | [m] | [m] | [m] | [%] |

Optional estimated volume: [unit³ or m³ only after metric scale is verified]. State the rectangular-room assumption and discuss whether it is appropriate for the room used. For ETH3D, report reconstructed values in calibration units unless a metric scale conversion is confirmed; do not invent tape-measure reference values.

## 6. Discussion and limitations

Discuss the effect of calibration accuracy, baseline, camera synchronization, texture, disparity failures, selected corner uncertainty, occlusion, room geometry, and the assumption that the room is approximately rectangular.

## 7. Conclusion

Summarize what was implemented and report only measured results supported by the experiments.

## References

1. Shree K. Nayar, *First Principles of Computer Vision — Uncalibrated Stereo*, FPCV-4-2, Columbia University, April 2025. https://cave.cs.columbia.edu/Statics/monographs/Uncalibrated%20Stereo%20FPCV-4-2.pdf
2. OpenCV Documentation, Camera Calibration and 3D Reconstruction. https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
3. [Add any further sources actually used.]
4. ETH3D, “SLAM Datasets” and “SLAM Documentation.” https://eth3d.ethz.ch/slam_datasets and https://eth3d.ethz.ch/slam_documentation.
5. Schöps, T., Sattler, T., and Pollefeys, M. (2019). “BAD SLAM: Bundle Adjusted Direct RGB-D SLAM.” CVPR.
6. CSc 8830, Assignment 7, Georgia State University, Fall 2026.
