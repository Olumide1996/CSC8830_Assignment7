# Assignment 7 — Problem 2: Uncalibrated Stereo Derivation (Handwritten Guide)

**Important:** The assignment requires the derivation to be handwritten. Use this document as a study/working guide, then write the derivation yourself on paper and scan it into the final PDF. Do not submit this typed guide as the required handwritten section.

## 1. Meaning of “uncalibrated stereo” in the professor's linked lecture

The linked *First Principles of Computer Vision — Uncalibrated Stereo* lecture assumes that the intrinsic matrices of the two cameras are known, while their relative rotation and translation are not known initially. The task is therefore to estimate the stereo extrinsics from image correspondences. This is the terminology used below.

Let the left and right image points be

\[
\tilde{p}_l=[u_l,v_l,1]^T,\qquad
\tilde{p}_r=[u_r,v_r,1]^T.
\]

The known camera intrinsic matrices are

\[
K_l=\begin{bmatrix}f_{xl}&0&o_{xl}\\0&f_{yl}&o_{yl}\\0&0&1\end{bmatrix},\qquad
K_r=\begin{bmatrix}f_{xr}&0&o_{xr}\\0&f_{yr}&o_{yr}\\0&0&1\end{bmatrix}.
\]

The normalized camera rays are

\[
\hat{x}_l=K_l^{-1}\tilde{p}_l,\qquad
\hat{x}_r=K_r^{-1}\tilde{p}_r.
\]

## 2. Epipolar constraint and essential matrix

Use the lecture's coordinate convention:

\[
x_l=R x_r+t,
\]

where \(R\) and \(t\) are the unknown relative rotation and translation. The epipolar plane contains the two camera centres and the 3-D point. Its normal is perpendicular to the two viewing rays. The resulting constraint is

\[
x_l^T [t]_\times R x_r=0,
\]

where

\[
[t]_\times=\begin{bmatrix}0&-t_z&t_y\\t_z&0&-t_x\\-t_y&t_x&0\end{bmatrix}.
\]

Define the essential matrix

\[
E=[t]_\times R.
\]

Substitute the image-to-ray equations. The unknown depths cancel, giving

\[
\tilde{p}_l^T K_l^{-T} E K_r^{-1}\tilde{p}_r=0.
\]

Define the fundamental matrix

\[
F=K_l^{-T}EK_r^{-1}.
\]

Therefore each corresponding image-point pair obeys

\[
\boxed{\tilde{p}_l^T F\tilde{p}_r=0}.
\]

## 3. Estimate the fundamental matrix from correspondences

Find at least eight reliable matching points in the left and right images. SIFT matches followed by a robust outlier-rejection step (such as RANSAC) can be used. For each correspondence \((u_l^{(i)},v_l^{(i)})\leftrightarrow(u_r^{(i)},v_r^{(i)})\), expand the epipolar constraint:

\[
\begin{aligned}
&(u_l^{(i)}u_r^{(i)})f_{11}+(u_l^{(i)}v_r^{(i)})f_{12}+u_l^{(i)}f_{13}\\
&+(v_l^{(i)}u_r^{(i)})f_{21}+(v_l^{(i)}v_r^{(i)})f_{22}+v_l^{(i)}f_{23}\\
&+u_r^{(i)}f_{31}+v_r^{(i)}f_{32}+f_{33}=0.
\end{aligned}
\]

Stack the equations into

\[
A f=0,
\]

where

\[
f=[f_{11},f_{12},f_{13},f_{21},f_{22},f_{23},f_{31},f_{32},f_{33}]^T.
\]

Solve the homogeneous least-squares problem using singular value decomposition (SVD). Reshape the solution into a 3×3 matrix. Enforce rank two by setting its smallest singular value to zero, then normalize its scale. In practice, normalize image coordinates before solving (the normalized eight-point algorithm) and use RANSAC to handle mismatched features.

## 4. Recover rotation and translation direction

Since the camera intrinsics are known,

\[
\boxed{E=K_l^T F K_r}.
\]

Enforce the essential-matrix singular-value structure. Compute

\[
E=U\,\mathrm{diag}(s,s,0)\,V^T.
\]

Let

\[
W=\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}.
\]

The candidate rotations are formed from \(UWV^T\) and \(UW^TV^T\). The candidate translation directions are \(+u_3\) and \(-u_3\), where \(u_3\) is the third column of \(U\). This gives four possible pose combinations. Select the physically valid one using the cheirality condition: reconstructed points must lie in front of both cameras.

The essential matrix determines translation **direction**, but not its absolute magnitude. Thus, the stereo pair is relatively oriented, but metric scale still needs a known baseline or another known physical length.

## 5. Triangulate the 3-D points

Use the chosen rotation and translation direction to form camera projection matrices. With the lecture's convention \(x_l=R x_r+t\), and the left camera as the reference world frame, one consistent pair is

\[
P_l=K_l[I\mid0],\qquad
P_r=K_r[R^T\mid-R^Tt].
\]

For a matched pair, solve the homogeneous projection equations

\[
\lambda_l\tilde{p}_l=P_lX_h,\qquad
\lambda_r\tilde{p}_r=P_rX_h,
\]

for the homogeneous 3-D point \(X_h=[X,Y,Z,W]^T\), for example by linear triangulation/SVD. Convert to Euclidean coordinates by dividing by \(W\):

\[
X_{3D}=[X/W,\;Y/W,\;Z/W]^T.
\]

Repeat for all selected object vertices. Dense stereo correspondence can be reduced to a one-dimensional epipolar-line search after rectification, as described in the linked lecture.

## 6. Convert the reconstruction to physical dimensions

The translation recovered from \(E\) has unknown scale. Let its unit direction be \(\hat{t}\), and let the measured physical camera baseline be \(B\). Then

\[
t_{metric}=B\hat{t}.
\]

The reconstructed 3-D points must be scaled by the same factor. If the triangulation was performed with a unit-length baseline, and a reconstructed edge has length \(d_{unit}\), then

\[
s=B,\qquad d_{metric}=s\,d_{unit}.
\]

Alternatively, if a known reference edge of true length \(L_{known}\) reconstructs to \(L_{recon}\), use

\[
s=\frac{L_{known}}{L_{recon}},\qquad X_{metric}=sX_{recon}.
\]

For an object with ordered reconstructed vertices \(X_1,\ldots,X_n\), calculate each visible edge:

\[
\boxed{d_i=\|X_{i+1}-X_i\|_2}
\]

and close the polygon with \(X_{n+1}=X_1\). A rectangle reports its two unique side lengths (or averages opposite sides); a circle uses two opposite reconstructed boundary points for diameter.

## 7. Scale limitation to state in the solution

With unknown relative camera pose, the essential matrix gives translation only up to scale. Therefore, **absolute object dimensions cannot be obtained from two uncalibrated images alone unless one metric quantity is supplied**, such as the camera baseline or a known reference length. This is not a software limitation; it is a geometric scale ambiguity. State the chosen scale reference and show how it is applied.

## 8. Suggested order for the handwritten pages

1. Define the two cameras, known intrinsics, image points, and unknown \(R,t\).
2. Draw a small epipolar-geometry diagram and derive \(E=[t]_\times R\).
3. Derive \(F=K_l^{-T}EK_r^{-1}\) and \(\tilde{p}_l^TF\tilde{p}_r=0\).
4. Expand one correspondence into a linear equation and stack the rows into \(Af=0\).
5. Show the SVD steps to estimate rank-two \(F\), then compute and decompose \(E\).
6. Explain cheirality, triangulation, and the metric-scale step.
7. Finish with the Euclidean edge-length equations for the object's dimensions.

## Reference for this derivation

Shree K. Nayar, *First Principles of Computer Vision — Uncalibrated Stereo*, FPCV-4-2, Columbia University, April 2025. The linked lecture develops the assumption of known camera intrinsics, unknown relative pose, epipolar geometry, fundamental-matrix estimation, essential-matrix decomposition, correspondences, and depth recovery.
