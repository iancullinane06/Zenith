"""Display an STL mesh and manipulate it using calibrated hand gestures."""

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import vtk

from pose_recognition import DEFAULT_CALIBRATION, GestureMotion, GestureRecognizer, TrackingWorker
from ork_importer import load_ork


def load_mesh(path: Path, reduction: float = 0.0) -> vtk.vtkActor:
    if not math.isfinite(reduction) or not 0 <= reduction < 1:
        raise ValueError("Mesh reduction must be at least 0 and less than 1.")
    if not path.is_file():
        raise FileNotFoundError(f"STL file not found: {path}")
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if mesh is None or mesh.GetNumberOfPoints() == 0 or mesh.GetNumberOfCells() == 0:
        raise ValueError(f"STL file contains no readable triangles: {path}")
    if reduction:
        original_count = mesh.GetNumberOfCells()
        decimator = vtk.vtkQuadricDecimation()
        decimator.SetInputData(mesh)
        decimator.SetTargetReduction(reduction)
        decimator.Update()
        mesh = decimator.GetOutput()
        if mesh is None or mesh.GetNumberOfCells() == 0:
            raise ValueError("Mesh reduction produced no triangles.")
        print(f"Mesh triangles: {original_count} -> {mesh.GetNumberOfCells()}")
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.35, 0.72, 0.95)
    actor.GetProperty().SetInterpolationToPhong()
    # Rotate around the mesh center even when the STL is far from the origin.
    actor.SetOrigin(mesh.GetCenter())
    return actor


def load_model(path: Path, reduction: float = 0.0) -> vtk.vtkActor:
    if path.suffix.lower() == ".ork":
        return load_ork(path, reduction)
    return load_mesh(path, reduction)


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


def run(model_file: Path, model_path: Path, camera_index: int, calibration_path: Path,
        smoothing: float = 0.3, stable_frames: int = 2, reduction: float = 0.0) -> None:
    motion = GestureMotion(smoothing, stable_frames)
    actor = load_model(model_file, reduction)
    tracker = GestureRecognizer(model_path, camera_index)
    worker = None
    try:
        if not tracker.calibration_menu(calibration_path):
            return
        renderer = vtk.vtkRenderer()
        renderer.SetBackground(0.09, 0.11, 0.15)
        renderer.AddActor(actor)
        window = vtk.vtkRenderWindow()
        window.SetWindowName("Hand-controlled 3D viewer")
        window.SetSize(900, 700)
        window.AddRenderer(renderer)
        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        renderer.ResetCamera()
        window.Render()
        interactor.Initialize()
        errors: list[Exception] = []
        worker = TrackingWorker(tracker)
        worker.start()
        sequence = 0
        generation = None
        render_ms = 0.0
        stale = False

        def on_timer(_object: object, _event: str) -> None:
            nonlocal sequence, generation, render_ms, stale
            try:
                snapshot = worker.latest()
                if snapshot is not None and time.monotonic() - snapshot.captured_at > 0.35:
                    if not stale:
                        motion.reset()
                        stale = True
                        frame = snapshot.frame.copy()
                        cv2.putText(frame, "Tracking stalled - motion paused", (10, 25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        cv2.imshow("Hand controls", frame)
                elif snapshot is not None and snapshot.sequence != sequence:
                    sequence = snapshot.sequence
                    if stale or snapshot.generation != generation:
                        motion.reset()
                    stale = False
                    generation = snapshot.generation
                    frame = snapshot.frame.copy()
                    tracker.draw(frame, snapshot.hands)
                    result = motion.update(snapshot.hands)
                    mode = result[0] if result else "idle"
                    if result:
                        apply_motion(renderer, actor, *result)
                        start = time.perf_counter()
                        window.Render()
                        render_ms = (time.perf_counter() - start) * 1000
                    cv2.putText(frame, f"{mode} | Q: quit", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Tracking {snapshot.tracking_ms:.0f} ms "
                                f"({snapshot.fps:.1f} FPS) | Render {render_ms:.0f} ms",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow("Hand controls", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty("Hand controls", cv2.WND_PROP_VISIBLE) < 1:
                    interactor.TerminateApp()
                    return
            except Exception as exc:
                errors.append(exc)
                interactor.TerminateApp()

        interactor.AddObserver("TimerEvent", on_timer)
        interactor.CreateRepeatingTimer(15)
        interactor.Start()
        if errors:
            raise RuntimeError("Hand tracking or rendering failed.") from errors[0]
    finally:
        if worker is not None:
            worker.stop()
        tracker.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_file", type=Path, help="STL mesh or OpenRocket .ork file to display")
    parser.add_argument("--model", type=Path, default=Path("hand_landmarker.task"),
                        help="MediaPipe hand landmarker model (default: hand_landmarker.task)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="Calibration data file (default: hand_calibration.json beside the scripts)")
    parser.add_argument("--smoothing", type=float, default=0.3,
                        help="Motion smoothing: 0 < value <= 1; smaller is steadier (default: 0.3)")
    parser.add_argument("--stable-frames", type=int, default=2,
                        help="Matching frames before motion is activated (default: 2)")
    parser.add_argument("--decimate", type=float, default=0.0,
                        help="Fraction of STL triangles to remove, from 0 to less than 1 (default: 0)")
    args = parser.parse_args()
    try:
        run(args.model_file, args.model, args.camera, args.calibration,
            args.smoothing, args.stable_frames, args.decimate)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
