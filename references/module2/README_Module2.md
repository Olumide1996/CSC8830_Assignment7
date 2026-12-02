# CSc 8830 Computer Vision — Module 2 Assignment

This project implements the Module 2 perspective measurement assignment using
Python, OpenCV, NumPy, Pandas, and Streamlit.

The project uses a calibrated smartphone camera to detect points on a known
4×4 target and estimate real-world 2D distances from an image.

## Project structure

```text
module2_solution/
│
├── app/
│   └── app.py
│
├── calibration/
│   ├── images/
│   ├── measurement/
│   │   ├── validation.jpg
│   │   ├── Primary/
│   │   ├── Supplementary/
│   │   └── Not used/
│   ├── calibrate.py
│   ├── camera_calibration.npz
│   └── camera_calibration.txt
│
├── src/
│   ├── geometry.py
│   └── measure_dimensions.py
│
├── tests/
│
├── outputs/
│
├── report/
│
├── experiment_template.csv
├── README.md
└── requirements.txt
```

## Assignment implementation

### Step 1 — Camera calibration

The smartphone camera was calibrated using OpenCV and chessboard images.

The calibration script is:

```text
calibration/calibrate.py
```

The calibration images are stored in:

```text
calibration/images/
```

The calibration was performed using:

- 19 images found
- 18 usable images
- chessboard pattern: 5 × 8 inner corners
- square size: 30 mm

The resulting calibration file is:

```text
calibration/camera_calibration.npz
```

A readable summary is also saved as:

```text
calibration/camera_calibration.txt
```

The final calibration produced a mean reprojection error of approximately:

```text
0.6274 pixels
```

### Step 2 — Real-world 2D measurement

The measurement system uses a 4×4 point target:

```text
A   B   C   D
E   F   G   H
I   J   K   L
M   N   O   P
```

Adjacent points are 5 cm apart.

The measurement program is:

```text
src/measure_dimensions.py
```

The program:

1. Loads the camera calibration.
2. Corrects lens distortion.
3. Detects the 16 target points.
4. Uses the four outer target points to establish a planar perspective transformation.
5. Converts the image coordinates to real-world 2D coordinates.
6. Calculates distances between selected point pairs.
7. Reports measurement errors and statistics.
8. Saves an annotated image and CSV results.

The validation photograph used in the final experiment is:

```text
calibration/measurement/validation.jpg
```

### Step 3 — 20-measurement validation experiment

The physical target was placed on a wall and photographed from a measured camera-to-target distance of:

```text
98.5 inches
```

which is approximately:

```text
2.502 m
```

This satisfies the requirement to perform the validation experiment at a distance greater than 2 m.

Twenty different point-to-point measurements were evaluated.

The final validation statistics were:

| Statistic | Result |
|---|---:|
| Mean absolute error | 0.0925 cm |
| RMSE | 0.1176 cm |
| Mean absolute percentage error | 1.59% |
| Maximum percentage error | 5.00% |

The measurement results are saved to:

```text
outputs/measurement_results.csv
```

The annotated validation image is saved to:

```text
outputs/measurement_annotated.jpg
```

### Theory

The mathematical theory for the two-camera case is documented in:

```text
report/theory.md
```

The theory covers:

- the pinhole camera model
- camera intrinsic parameters
- projection of a 3D point
- relative rotation and translation between cameras
- normalized image coordinates
- the essential matrix
- the fundamental matrix
- the relationship between the two camera views
- the connection between the theory and the measurement experiment

## Installation

### 1. Create the virtual environment

On Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install the required packages

```powershell
pip install -r requirements.txt
```

## Running the camera calibration

From the project root:

```powershell
python calibration\calibrate.py --images calibration\images --cols 5 --rows 8 --square-mm 30
```

This creates:

```text
calibration/camera_calibration.npz
```

and:

```text
calibration/camera_calibration.txt
```

## Running the measurement program

From the project root:

```powershell
python src\measure_dimensions.py
```

The program reads:

```text
calibration/camera_calibration.npz
calibration/measurement/validation.jpg
```

and produces:

```text
outputs/measurement_annotated.jpg
outputs/measurement_results.csv
```

## Running the automated tests

The project includes automated tests for the geometry and statistics functions.

Run:

```powershell
python -m pytest -q
```

The current test suite passes all tests:

```text
3 passed
```

## Running the web application

The project includes a Streamlit web application:

```text
app/app.py
```

Start it with:

```powershell
streamlit run app\app.py
```

The application runs locally in a web browser.

The web application allows the user to:

1. Upload the camera calibration file.
2. Upload a measurement photograph.
3. Detect the 16-point target.
4. Display the detected target points.
5. Display the estimated real-world coordinates.
6. Run the 20-measurement validation.
7. Display the measurement error statistics.
8. Download the measurement results as a CSV file.

## Final validation

The web application was tested using:

```text
camera_calibration.npz
validation.jpg
```

The web application successfully detected all 16 target points and reproduced the final validation statistics:

```text
Mean absolute error: 0.0925 cm
RMSE: 0.1176 cm
Mean absolute percentage error: 1.59%
Maximum percentage error: 5.00%
```

## Notes

The calibration parameters and measurement results in this repository come
from the actual smartphone experiment used for the assignment.

The 4×4 target uses known 5 cm spacing between adjacent points, which provides
the ground-truth distances for the validation experiment.

The `Primary`, `Supplementary`, and `Not used` image folders contain the
photographs collected during the physical experiment.
