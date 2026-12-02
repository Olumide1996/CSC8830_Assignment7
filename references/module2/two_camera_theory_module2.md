# Theory: Relationship Between Two Cameras

## 1. Introduction

In this part of the assignment, I consider a 3D point \(P=(X,Y,Z)\) that can be seen by two cameras.

Camera 1 is treated as the reference camera and stays fixed. Camera 2 is moved to another position and is also rotated so that it views the scene from an angle.

My goal is to describe mathematically how the image coordinates of the same 3D point change between the two cameras.

---

## 2. Assumptions

For the derivation, I make the following assumptions:

1. Both cameras can be modeled using the pinhole camera model.
2. Camera distortion is either small or has already been corrected using calibration.
3. The scene does not move between the two images.
4. Camera 1 is used as the reference coordinate system.
5. The relative rotation and translation between the two cameras are known or can be estimated.
6. The intrinsic parameters of the cameras are known from calibration.
7. The same point \(P\) can be seen in both camera images.
8. Homogeneous coordinates are used for the image points.

These assumptions make the geometry easier to describe and are reasonable for the setup used in this assignment.

---

## 3. Camera Intrinsic Parameters

The intrinsic parameters describe the internal properties of a camera.

They are represented by the matrix

\[
K =
\begin{bmatrix}
f_x & 0 & c_x \\
0 & f_y & c_y \\
0 & 0 & 1
\end{bmatrix}
\]

where:

- \(f_x\) is the focal length in pixels in the x direction,
- \(f_y\) is the focal length in pixels in the y direction,
- \(c_x\) and \(c_y\) are the coordinates of the principal point.

For this assignment, these values are obtained from the camera calibration step using the smartphone camera and OpenCV.

The calibration performed for the experiment gave a mean reprojection error of about 0.627 pixels. The calibration also produced the camera matrix and distortion coefficients that are used later in the measurement process.

---

## 4. Projection From Camera 1

Camera 1 is the reference camera, so a 3D point can be written as

\[
P_1 =
\begin{bmatrix}
X\\
Y\\
Z
\end{bmatrix}
\]

The corresponding image point is written in homogeneous form as

\[
\tilde{x}_1 =
\begin{bmatrix}
u_1\\
v_1\\
1
\end{bmatrix}
\]

Using the pinhole camera model, the relationship is

\[
s_1\tilde{x}_1 = K_1P_1
\]

where \(s_1\) is a scale factor.

If the equation is expanded, the image coordinates are

\[
u_1 = f_{x1}\frac{X}{Z}+c_{x1}
\]

and

\[
v_1 = f_{y1}\frac{Y}{Z}+c_{y1}
\]

This shows that the location of the point in the image depends on the 3D position of the point and the camera's intrinsic parameters.

---

## 5. Moving From Camera 1 to Camera 2

Camera 2 has a different position and orientation.

The rotation between the two cameras is represented by a \(3\times3\) matrix \(R\), and the translation is represented by

\[
t =
\begin{bmatrix}
t_x\\
t_y\\
t_z
\end{bmatrix}
\]

The coordinates of the same point in Camera 2 are therefore

\[
P_2 = RP_1+t
\]

or, written out,

\[
\begin{bmatrix}
X_2\\
Y_2\\
Z_2
\end{bmatrix}
=
R
\begin{bmatrix}
X\\
Y\\
Z
\end{bmatrix}
+
\begin{bmatrix}
t_x\\
t_y\\
t_z
\end{bmatrix}
\]

This equation accounts for both the rotation and the change in position between the cameras.

---

## 6. Projection Into Camera 2

Once the point has been transformed into the coordinate system of Camera 2, it is projected into the second image.

The image coordinates are written as

\[
\tilde{x}_2 =
\begin{bmatrix}
u_2\\
v_2\\
1
\end{bmatrix}
\]

and the projection equation is

\[
s_2\tilde{x}_2 = K_2P_2
\]

Substituting the transformation from Camera 1 gives

\[
s_2\tilde{x}_2 =
K_2(RP_1+t)
\]

This is the main relationship between the 3D point and its image location in Camera 2.

---

## 7. Expanded Form

The transformed point in Camera 2 is

\[
P_2 =
\begin{bmatrix}
X_2\\
Y_2\\
Z_2
\end{bmatrix}
=
RP_1+t
\]

Using the pinhole model, the image coordinates become

\[
u_2 =
f_{x2}\frac{X_2}{Z_2}+c_{x2}
\]

and

\[
v_2 =
f_{y2}\frac{Y_2}{Z_2}+c_{y2}
\]

Since \(X_2\), \(Y_2\), and \(Z_2\) come from the equation \(RP_1+t\), the coordinates seen by Camera 2 depend on both the rotation and the translation of the second camera.

---

## 8. If the Same Camera Is Used

In this assignment, the cameras can be thought of as using the same smartphone camera model. In that case, the intrinsic matrices can be approximated as being the same:

\[
K_1 \approx K_2 = K
\]

Then the projection for Camera 2 becomes

\[
s_2\tilde{x}_2 = K(RP_1+t)
\]

The difference between the image coordinates in the two views is then mainly due to the relative position and orientation of the cameras.

---

## 9. Normalized Image Coordinates

It is also useful to remove the camera's intrinsic parameters and work with normalized image coordinates.

For Camera 1,

\[
\hat{x}_1 = K_1^{-1}\tilde{x}_1
\]

and for Camera 2,

\[
\hat{x}_2 = K_2^{-1}\tilde{x}_2
\]

The relationship can then be written as

\[
\lambda_2\hat{x}_2
=
R(\lambda_1\hat{x}_1)+t
\]

where \(\lambda_1\) and \(\lambda_2\) represent the depth of the point along each camera ray.

The depth is not normally known from one image alone, which is one of the reasons multiple camera views are useful for recovering 3D information.

---

## 10. Rotation and Translation

The rotation matrix \(R\) describes how Camera 2 is oriented relative to Camera 1.

One way to represent the rotation is

\[
R = R_z(\gamma)R_y(\beta)R_x(\alpha)
\]

where the three angles describe rotations around the coordinate axes.

The translation between the cameras is

\[
t =
\begin{bmatrix}
t_x\\
t_y\\
t_z
\end{bmatrix}
\]

and the physical distance between the camera centers is

\[
\|t\| =
\sqrt{t_x^2+t_y^2+t_z^2}
\]

In an actual experiment, the translation can be measured physically or estimated from known camera poses.

---

## 11. Parameters Used in the Model

The main parameters in the equations are:

| Parameter | Meaning | How it is obtained |
|---|---|---|
| \(f_x,f_y\) | Focal lengths in pixels | Camera calibration |
| \(c_x,c_y\) | Principal point | Camera calibration |
| \(K\) | Camera intrinsic matrix | OpenCV calibration |
| \(R\) | Relative rotation between cameras | Camera pose or known orientation |
| \(t\) | Relative translation between cameras | Measured or estimated camera displacement |
| \(X,Y,Z\) | 3D location of a point | Scene geometry or 3D reconstruction |
| \(u,v\) | Image coordinates | Image feature detection |

The intrinsic parameters remain fixed as long as the camera configuration does not change. The rotation and translation describe the position of Camera 2 relative to Camera 1.

---

## 12. Essential Matrix

The relative motion between the two cameras can also be represented using the essential matrix.

It is defined as

\[
E=[t]_\times R
\]

where

\[
[t]_\times =
\begin{bmatrix}
0 & -t_z & t_y\\
t_z & 0 & -t_x\\
-t_y & t_x & 0
\end{bmatrix}
\]

Using normalized image coordinates, corresponding points must satisfy

\[
\hat{x}_2^T E\hat{x}_1 = 0
\]

This is the epipolar constraint.

It means that once the relative camera position and orientation are known, a point seen in one image has a geometric constraint on where its matching point can appear in the other image.

---

## 13. Fundamental Matrix

If pixel coordinates are used instead of normalized coordinates, the fundamental matrix can be calculated from the essential matrix:

\[
F = K_2^{-T}EK_1^{-1}
\]

The corresponding image points then satisfy

\[
\tilde{x}_2^T F\tilde{x}_1 = 0
\]

The fundamental matrix therefore gives a direct relationship between corresponding image points in the two camera images.

---

## 14. Final Relationship

The main equations used in this derivation can be summarized as

\[
P_2 = RP_1+t
\]

followed by

\[
s_1\tilde{x}_1 = K_1P_1
\]

and

\[
s_2\tilde{x}_2 = K_2P_2
\]

Therefore,

\[
s_2\tilde{x}_2 =
K_2(RP_1+t)
\]

This gives the mathematical relationship between a 3D point and its image coordinates in the two camera views.

The camera calibration provides the intrinsic parameters. The relative rotation and translation describe how Camera 2 is positioned with respect to Camera 1.

---

## 15. Connection to the Measurement Experiment

The same perspective projection ideas are used in the measurement part of this assignment.

First, the smartphone camera is calibrated to obtain the intrinsic parameters and distortion coefficients. After correcting the image for lens distortion, the points on the physical target can be located in the image.

Since the target is planar and its point spacing is known, a perspective transformation can be used to convert the image coordinates into real-world 2D coordinates.

The resulting coordinates are then used to calculate distances between points. Those calculated distances are compared with the known physical distances of the target to estimate the measurement error.