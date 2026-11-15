"""Display an STL mesh and manipulate it using calibrated hand gestures."""

import argparse
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import vtk

from pose_recognition import DEFAULT_CALIBRATION, GestureMotion, GestureRecognizer


def load_mesh(path: Path) -> vtk.vtkActor:
    if not path.is_file():
        raise FileNotFoundError(f"STL file not found: {path}")
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh is None or mesh.GetNumberOfPoints() == 0 or mesh.GetNumberOfCells() == 0:
        raise ValueError(f"STL file contains no readable triangles: {path}")
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.35, 0.72, 0.95)
    actor.GetProperty().SetInterpolationToPhong()
    # Rotate around the mesh center even when the STL is far from the origin.
    actor.SetOrigin(mesh.GetCenter())
    return actor


def apply_motion(renderer: vtk.vtkRenderer, actor: vtk.vtkActor,
                 mode: str, delta: tuple[float, ...]) -> None:
    if mode == "rotate":
        actor.RotateY(delta[0] * 180)
        actor.RotateX(delta[1] * 180)
    elif mode == "pan":
        camera = renderer.GetActiveCamera()
        direction = np.array(camera.GetDirectionOfProjection())
        up = np.array(camera.GetViewUp())
        right = np.cross(direction, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        distance = camera.GetDistance()
        height = (2 * camera.GetParallelScale() if camera.GetParallelProjection()
                  else 2 * distance * math.tan(math.radians(camera.GetViewAngle()) / 2))
        size = renderer.GetRenderWindow().GetSize()
        aspect = size[0] / max(size[1], 1)
        shift = -delta[0] * height * aspect * right + delta[1] * height * up
        camera.SetPosition(*(np.array(camera.GetPosition()) + shift))
        camera.SetFocalPoint(*(np.array(camera.GetFocalPoint()) + shift))
    elif mode == "zoom":
        camera = renderer.GetActiveCamera()
        factor = math.exp(delta[0] * 3)
        if camera.GetParallelProjection():
            camera.SetParallelScale(camera.GetParallelScale() / factor)
        else:
            camera.Dolly(factor)
    renderer.ResetCameraClippingRange()


def run(stl_path: Path, model_path: Path, camera_index: int, calibration_path: Path) -> None:
    actor = load_mesh(stl_path)
    tracker = GestureRecognizer(model_path, camera_index)
    try:
        if not tracker.calibration_menu(calibration_path):
            return
        renderer = vtk.vtkRenderer()
        renderer.SetBackground(0.09, 0.11, 0.15)
        renderer.AddActor(actor)
        window = vtk.vtkRenderWindow()
        window.SetWindowName("STL hand viewer")
        window.SetSize(900, 700)
        window.AddRenderer(renderer)
        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        renderer.ResetCamera()
        window.Render()
        interactor.Initialize()
        motion = GestureMotion()
        errors: list[Exception] = []

        def on_timer(_object: object, _event: str) -> None:
            try:
                frame, hands, _features = tracker.read()
                tracker.draw(frame, hands)
                result = motion.update(hands)
                mode = result[0] if result else "idle"
                if result:
                    apply_motion(renderer, actor, *result)
                cv2.putText(frame, f"{mode} | Q: quit", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Hand controls", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty("Hand controls", cv2.WND_PROP_VISIBLE) < 1:
                    interactor.TerminateApp()
                    return
                window.Render()
            except Exception as exc:
                errors.append(exc)
                interactor.TerminateApp()

        interactor.AddObserver("TimerEvent", on_timer)
        interactor.CreateRepeatingTimer(30)
        interactor.Start()
        if errors:
            raise RuntimeError("Hand tracking or rendering failed.") from errors[0]
    finally:
        tracker.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", type=Path, help="STL mesh to display")
    parser.add_argument("--model", type=Path, default=Path("hand_landmarker.task"),
                        help="MediaPipe hand landmarker model (default: hand_landmarker.task)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="Calibration data file (default: hand_calibration.json beside the scripts)")
    args = parser.parse_args()
    try:
        run(args.stl, args.model, args.camera, args.calibration)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
