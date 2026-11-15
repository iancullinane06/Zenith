# Hand-controlled STL viewer

A webcam and MediaPipe track up to two hands. An SVM learns three hand poses
from your calibration samples; VTK displays an STL mesh.

## Setup (Windows)

Use 64-bit Python 3.11. From this folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "hand_landmarker.task"
.\.venv\Scripts\python.exe stl_viewer.py "C:\path\to\model.stl"
```

The model download is Google's official MediaPipe hand landmarker. It is not
included in this project. Specify another location with `--model`, or another
webcam index with `--camera 1`. Camera frames are processed locally.

## Calibration

At startup the webcam window displays a menu and whether a calibration file
exists. Press **C** to calibrate or recalibrate, **S** to start with saved
calibration, or **Q** to quit. If a saved file is invalid, an error is shown
and you can press **C** to replace it.

Keep the **Hand controls** window focused and show **one hand**. Hold each key
until its counter reaches 30, varying the hand's angle and position slightly:

* **1**: open hand, fingers apart.
* **2**: touch the index fingertip to the thumb; keep the other fingers extended.
* **3**: closed fist.

Press **T** when all three counters reach 30. Press **Q** or Escape to cancel
and return to the menu without replacing the saved calibration. After training,
the samples are saved in `hand_calibration.json` beside the scripts and the
viewer starts. The SVM is retrained from these samples when the saved
calibration is used; no executable model is loaded. Use `--calibration` to
choose a different file (its parent folder must already exist). Calibration
data contains hand landmark-derived features, so treat it as personal data.
If the viewer confuses poses, recalibrate with more varied samples. The classifier
always chooses one of the three trained poses; untrained poses are not rejected.
Both hands can be used after calibration, but calibration samples must contain
exactly one hand. Hold the calibration keys long enough for the counter to
increase; the webcam window must have keyboard focus.

## Controls

* One pinching hand: move the hand to rotate the object.
* Two pinching hands: move hands apart to zoom in, together to zoom out.
* One closed fist: move the hand to pan the view.
* An open hand does not control the object. Release or change pose to stop;
  conflicting gestures are ignored.

Movement starts after the first frame of a new gesture to avoid jumps. Small
motions work best; tracking can vary with lighting and occlusion. Focus the
webcam window and press **Q** or Escape to exit, or close the viewer. The VTK
window also supports its usual mouse controls.

## Troubleshooting

If Windows reports that an application-control policy blocked a Python
extension DLL, ask your administrator to permit the required libraries. The
viewer requires VTK, and calibration requires scikit-learn. A webcam, desktop
session and graphics support are also required.

To run the gesture unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_pose_recognition
```
