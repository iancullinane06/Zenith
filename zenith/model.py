"""Load models and apply viewer motion."""

import math
from pathlib import Path

import numpy as np
import vtk

from .ork_importer import load_ork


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
