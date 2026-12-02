# ETH3D `sfm_lab_room_1` integration notes

## Dataset source and attribution

The sample sequence is from the ETH3D SLAM benchmark: `sfm_lab_room_1` (263 frames). ETH3D describes it as a camera moving through a cluttered laboratory room. The sequence was recorded outside the Vicon system; its camera trajectory ground truth was determined using Structure-from-Motion.

Official resources:

- ETH3D SLAM datasets: https://eth3d.ethz.ch/slam_datasets
- ETH3D SLAM data format: https://eth3d.ethz.ch/slam_documentation
- Schöps, T., Schönberger, J. L., Galliani, S., Sattler, T., Schindler, K., Pollefeys, M., and Geiger, A. (2019). “BAD SLAM: Bundle Adjusted Direct RGB-D SLAM.” CVPR.
- ETH3D dataset license: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International. Check the official ETH3D page for current terms and attribution requirements before redistribution.

## Files used

- `rgb/`: camera 1 images (263 frames).
- `rgb2/`: camera 2 images (263 frames).
- `calibration.txt`: camera 1 intrinsics, stored as `fx fy cx cy`.
- `calibration2.txt`: camera 2 intrinsics, stored as `fx fy cx cy`.
- `extrinsics_1_2.txt`: 3 × 4 rigid transform that maps 3-D points from camera 2 into camera 1.
- `groundtruth.txt`: camera trajectory. It is retained for possible future multi-frame work, but the current interactive room-corner measurement tab uses a single synchronized stereo pair.

The two PNG folders contain identical timestamp names. The image size is 743 × 465 for camera 1 and 741 × 460 for camera 2. The application uses camera 2 (`rgb2`) as the left image and camera 1 (`rgb`) as the right image. Camera 1 is centre-cropped to 741 × 460 and its principal point is adjusted for the crop.

## Processing pipeline

1. Load camera intrinsics from the two calibration text files.
2. Load the camera-2-to-camera-1 rigid transform from `extrinsics_1_2.txt`.
3. Use camera 2 as the left camera and camera 1 as the right camera. This means the supplied transform is already in the left-to-right direction expected by OpenCV's stereo rectification function.
4. Create stereo rectification maps with `cv2.stereoRectify` and `cv2.initUndistortRectifyMap`.
5. Rectify each synchronized image pair.
6. Compute left-view disparity with OpenCV StereoSGBM.
7. Reproject disparity into 3-D using the `Q` matrix.
8. If the user selects the eight floor/ceiling corners, calculate the rectangular-room dimensions from their 3-D coordinates.

The frame rate for datasets whose names begin with `sfm_` is approximately 13.6 Hz according to ETH3D documentation. The application uses the timestamp-matched image sequence as video frames.

## Scale and validity limitations

The norm of the supplied stereo translation is approximately 0.08991038 in the unit used by the calibration. ETH3D's SLAM format documentation explains the transform direction and the camera model, but does not explicitly label the length unit of this transform. Therefore, this project reports raw reconstructed dimensions in **calibration units** by default. A conversion to metres must be independently justified before metric values are reported.

The ETH3D dataset page identifies `sfm_lab_room_1` as a cluttered laboratory-room recording, not a residential-house recording. It does not supply independently measured room width, length, and height. Consequently:

- A successful disparity map demonstrates stereo depth processing, not room-dimension accuracy.
- A room-size estimate from selected points is a reconstruction result, not verified ground truth.
- The eight corners must all be visible and have reliable disparity in the selected stereo pair. The scene may not expose all four floor and four ceiling corners together.
- If the instructor expects a room in a house or independently validated dimensions, capture a synchronized residential-room stereo sequence or obtain approval for this dataset and its limitations.

## Sample processing check

The project was tested on synchronized frame index 40 (timestamp `1540991552.662504`). SIFT ratio-test matches showed the median absolute vertical mismatch decreasing from about 76.07 px before rectification to about 0.34 px after rectification (57 accepted matches after rectification; 90th-percentile vertical mismatch about 1.87 px). With a 128-pixel disparity search range and a 5-pixel matching block, StereoSGBM produced valid positive depth over about 70.15% of the image. The median positive depth was about 1.597 calibration units for this frame. Reproduce the check with:

```powershell
python src\validate_eth3d_stereo.py
```

The script saves a rectified pair, disparity preview, depth preview, and JSON diagnostics in `outputs/eth3d/`. These are processing diagnostics for one frame and one parameter choice, not ground-truth room dimensions or an accuracy claim.
