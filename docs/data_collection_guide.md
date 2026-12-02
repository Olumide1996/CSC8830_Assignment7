# Assignment 7 — Data Collection Guide

This guide lists the real-world inputs required before the applications can produce defensible measurements.

## A. Stereo rig

Use two cameras fixed to a rigid bar/tripod mount. Keep their relative position and orientation unchanged between calibration, object measurements, and room videos.

- Use the same resolution, frame rate, focus setting, and zoom setting throughout.
- Disable digital zoom and avoid changing lenses or camera modes after calibration.
- Keep both cameras pointing in approximately the same direction, with overlapping fields of view.
- Record which camera is LEFT and which is RIGHT; do not swap their order later.
- A baseline of roughly 100–250 mm is a reasonable starting point for indoor room/object capture, but the best value depends on working distance and field of view.
- Synchronize video recording. A clap or brief flash at the start helps identify the same time in both recordings.

If only one phone is available, a fixed two-position slider can be used for static-scene image pairs, provided the left/right camera positions and orientation are repeatable. It is not a substitute for synchronized stereo video while the camera is moving through the room. A two-camera rigid rig is preferred for Problem 3.

## B. Stereo calibration image pairs

The project defaults to the Module 2 report's checkerboard specification: **5 × 8 internal corners and 30 mm square size**. Verify that the physical checkerboard you use really has that pattern and square size. The older uploaded `calibrate.py` file uses a different 4 × 4 dot-target detector, so it is not the script for this new stereo calibration.

Capture at least 8, preferably 12–20, paired images:

1. Both cameras must see the same checkerboard pose in each pair.
2. Move/tilt the board between pairs so its corners appear across the image and at different orientations and distances.
3. Keep all corners visible and in focus in both images.
4. Give each left/right pair the same filename (for example `pair_001.jpg`).
5. Put left images in `calibration/stereo_left/` and right images in `calibration/stereo_right/`.

Run:

```powershell
python src\calibrate_stereo.py --left-dir calibration\stereo_left --right-dir calibration\stereo_right --cols 5 --rows 8 --square-mm 30
```

The output `calibration/stereo_calibration.npz` contains both cameras' intrinsics, the relative rotation/translation, rectification matrices, and the reprojection matrix `Q`. Because the checkerboard square size is entered in millimeters, the reconstructed 3-D coordinates are in millimeters.

## C. Problem 1 — object measurement image pair

1. Place a textured rectangular or polygonal object in the shared field of view. Printed text, edges, and surface details help stereo matching.
2. Capture the left and right images without moving the object or stereo rig.
3. Keep the full boundary visible in both images.
4. Avoid plain white walls, reflective/glossy surfaces, transparent items, motion blur, and strong occlusions.
5. In the web application, select the object's corners on the rectified LEFT image in clockwise order. For a circle, select two opposite diameter endpoints.

For an accurate validation, measure the same object with a ruler/caliper and compare the estimated dimensions with the physical measurement in the report.

## D. Problem 3 — room videos

1. Mount the stereo rig securely and keep the baseline fixed.
2. Record one video from each camera at the same resolution and frame rate.
3. Start both recordings together; use a clap/flash to check synchronization.
4. Slowly pan or move the rig so the same room features are visible in both cameras. Avoid rapid movement and motion blur.
5. Include a frame where four floor corners and the corresponding four ceiling corners are visible. If not all eight points are visible from one frame, capture another suitable view and use the view with the clearest geometry.
6. Do not move the cameras relative to each other during recording.
7. In the web application choose a frame index and, if necessary, adjust the right-video frame offset to align the same moment.
8. Click floor points F1–F4 clockwise, followed by ceiling points C1–C4 directly above their matching floor corners.

The room module models the room as a rectangular prism. The floor and ceiling corners must be identifiable and have valid stereo disparity. A single frame cannot reliably measure hidden corners; choose a view that shows the relevant geometry.

## E. Evidence to retain

Save the following for the report/video:

- Calibration pair count and calibration RMS/reprojection results.
- Stereo baseline and camera parameters.
- Original left/right image pair or selected video frame.
- Rectified left/right images and disparity preview.
- Annotated clicked points and their 3-D coordinates.
- Estimated dimensions and an independent tape/ruler measurement for validation.
- Errors, limitations, and any failed points caused by weak texture or occlusion.
