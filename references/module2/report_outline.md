# CSc 8830 — Module 2 Assignment Report

## Student
Name: ____________________

GitHub repository: ____________________

Web application URL: ____________________

## 1. Step 1 — Camera Calibration

### Equipment
Smartphone model: ____________________

Image resolution used: ____________________

Chessboard inner corners: ______ x ______

Square size: ______ mm

Number of calibration images: ______

### Results
Camera matrix K:

[insert the printed K matrix]

Distortion coefficients:

[insert coefficients]

RMS calibration error: ______ px

Mean reprojection error: ______ px

Insert 2–4 representative calibration images and/or detected-corner screenshots.

## 2. Step 2 — Perspective Measurement

### Model
After distortion correction, for a point on a plane at known perpendicular distance Z:

X = (u-cx)Z/fx
Y = (v-cy)Z/fy

For endpoints A and B:

D = sqrt((XA-XB)^2 + (YA-YB)^2).

Explain that K is produced by calibration, Z is measured experimentally, and (u,v) are image coordinates of selected endpoints.

Include screenshots of the web application demonstrating at least one measurement.

## 3. Step 3 — Experimental Validation

Camera-to-board distance: ______ m (>2 m)

Describe how the distance was measured.

Insert 20-row table from `experiment_template.csv` with true dimension, estimated dimension, error, absolute error, and percent error.

### Error statistics
Mean signed error: ______ m

Mean absolute error (MAE): ______ m

RMSE: ______ m

Maximum absolute error: ______ m

Mean absolute percentage error: ______ %

Sample standard deviation of signed error: ______ m

Discuss the main error sources: endpoint selection, distance measurement error, target non-parallelism, calibration error, lens distortion residuals, image resolution, and phone autofocus/zoom changes.

## 4. Theory — Camera 1 to Camera 2

Let K1 and K2 be the two intrinsic matrices. Let R21 and t21 be the fixed rotation and translation mapping camera-1 coordinates into camera-2 coordinates:

P2 = R21 P1 + t21.

Then:

s1 p1 = K1 P1

s2 p2 = K2(R21P1+t21)

and explicitly, if P1 = Z1[(u1-cx1)/fx1, (v1-cy1)/fy1, 1]^T,

u2 = fx2 P2x/P2z + cx2
v2 = fy2 P2y/P2z + cy2.

Explain how K1,K2 are calibrated and how R21,t21 are obtained by stereo calibration or a known rigid camera pose. Explain what is static versus variable.

## 5. Conclusion

State whether the application successfully estimates dimensions and summarize the observed validation accuracy.

## Appendix

- GitHub repository link
- Key source files / screenshots
- Any digitized handwritten derivations if required
- Video link/file reference if appropriate
