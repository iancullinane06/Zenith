# Hand-controlled 3D viewer

A webcam and MediaPipe track up to two hands. An SVM learns three hand poses
from your calibration samples; VTK displays an STL mesh or a generated model
from an OpenRocket `.ork` design.

## Setup (Windows)

Use 64-bit Python 3.11. From this folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "assets\hand_landmarker.task"
.\.venv\Scripts\python.exe -m zenith
```

In the desktop app, open an STL or OpenRocket `.ork` file using **Open model**
or **Ctrl+O**. You can also launch directly with a model:

```powershell
.\.venv\Scripts\python.exe -m zenith "C:\path\to\model.stl"
```

The app has four tabs:

* **Viewer** embeds the VTK renderer. Use the mouse to orbit, pan and zoom,
  reset the view with **Ctrl+R**, and save a PNG with **Ctrl+S**. The right
  sidebar offers **XY**, **XZ** and **ZY** model-space slicing buttons.
  Press a plane once to slice (purple), again to reverse the visible side
  (orange), and a third time to turn it off (grey). Selecting another plane
  switches the slice to that plane. Move the bottom slider (or press **Left**
  and **Right** in the Viewer) to change its position, or reset the slice. The
  slice follows the model when hand gestures rotate it. Slicing hides one side
  of the mesh without modifying the source file; it does not cap the cut.
* **Controls** adjusts smoothing and gesture stability immediately. Mesh
  reduction applies to the next model you open; use **Apply reduction** to
  reload the current model. Start or stop hand tracking here. Tracking is
  optional; the mouse viewer works without a camera or calibration.
* **Calibration** selects the camera, MediaPipe model and calibration file.
  Recalibration opens a separate camera window: follow the instructions in the
  tab and keep that window focused. Existing calibration is replaced only
  after successful training and saving. Stop or cancel calibration before
  closing the application.
* **Appearance** groups OpenRocket components by type. Select a group to
  change all its colors, or expand it to change an individual component.
  Groups with different component colors are marked as mixed. Body tubes
  default to grey, fins to purple, nose cones to blue, and other supported
  components to light grey. An STL has one color for the whole model. Colors
  are kept when applying mesh reduction but are not saved to the source file
  or between sessions.

Use **Ctrl+1** through **Ctrl+4** to switch tabs and **Ctrl+Q** to
quit. The camera and calibration file are used when tracking is next started;
stop and restart tracking after changing them.

Application modules and the desktop Qt stylesheet are in `zenith/`.
Unit tests are in `tests/`, and local model/calibration files belong in `assets/`.

The original standalone viewer remains available:

```powershell
.\.venv\Scripts\python.exe -m zenith.viewer "C:\path\to\model.stl"
# Or:
.\.venv\Scripts\python.exe -m zenith.viewer "C:\path\to\rocket.ork"
```

The model download is Google's official MediaPipe hand landmarker. It is not
included in this project. Specify another location with `--model`, or another
webcam index with `--camera 1`. Camera frames are processed locally.

## Calibration

In the standalone viewer, at startup the webcam window displays a menu and whether a calibration file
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
the samples are saved in `assets\hand_calibration.json` by default and the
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
* Two pinching hands: move hands apart to zoom out, together to zoom in.
* One closed fist: move the hand to pan the view.
* An open hand does not control the object. Release or change pose to stop;
  conflicting gestures are ignored.

Movement starts after the first frame of a new gesture to avoid jumps. Small
motions work best; tracking can vary with lighting and occlusion. Focus the
webcam window and press **Q** or Escape to exit, or close the viewer. The VTK
window also supports its usual mouse controls.

## Smoothness and performance

Tracking runs on a separate worker; the viewer uses its newest frame instead of
building up a queue. The webcam window shows tracking time (camera read,
MediaPipe and classification), tracking FPS and the latest motion-render time.
Times vary with your camera, computer and mesh; render time is not total
end-to-end latency. If tracking stalls, motion pauses after 350 ms and must
re-engage when fresh frames arrive.

The viewer smooths positions and zoom distance and waits for two matching
viewer updates before moving. Any detected gesture change or tracking loss
immediately resets motion, including changes between displayed frames.
Optional settings:

```powershell
.\.venv\Scripts\python.exe -m zenith.viewer "C:\path\to\model.stl" --smoothing 0.2 --stable-frames 2 --decimate 0.5
```

* `--smoothing`: from greater than 0 to 1; default `0.3`. Lower values reduce
  jitter but add lag. `1` disables smoothing.
* `--stable-frames`: matching viewer updates needed to engage; default `2`.
  Larger values resist false activations but delay movement. `1` is quickest.
* `--decimate`: fraction of triangles to remove, from `0` (default, original
  mesh) to less than `1`. For example, `0.5` targets a 50% reduction. This
  can change shape and details and may not reach the exact target. The original
  STL is never modified.

If tracking time is high, use good lighting, keep hands visible and reduce
other CPU load. If render time is high, try mesh decimation. Live interaction
is hardware-dependent, so tune these settings with your own camera and model.

## Troubleshooting

If Windows reports that an application-control policy blocked a Python
extension DLL, ask your administrator to permit the required libraries. The
viewer requires VTK, and calibration requires scikit-learn. A webcam, desktop
session and graphics support are also required.

To run the unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## OpenRocket models

Open `.ork` files directly to generate navigable geometry for body tubes, nose
cones, motor tubes, centering rings, bulkheads, and trapezoidal, elliptical, and
freeform fin sets. Component dimensions and positions are read from the XML
design inside the OpenRocket archive; plain XML design files are also accepted.
Missing `auto` radii are inferred from the containing tube or nearby supported
components when possible, including cached values stored as `auto <value>`.
The import is currently a read-only visual model, not an editable parametric
CAD document, and does not export STEP or other CAD formats. Other OpenRocket
component types are skipped. Fin sets are shown as flat-sided solids; airfoil
cross-sections and fillets are not modeled.
