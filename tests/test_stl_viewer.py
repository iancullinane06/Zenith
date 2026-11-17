import tempfile
import unittest
from pathlib import Path

import vtk

from zenith.viewer import apply_motion, load_mesh, load_model


class MeshLoadingTests(unittest.TestCase):
    def test_model_loader_dispatches_openrocket_files(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><length>0.2</length><radius>0.01</radius><thickness>0.001</thickness></bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            path.write_text(xml, encoding="utf-8")
            actor = load_model(path)
        self.assertGreater(actor.GetMapper().GetInput().GetNumberOfCells(), 0)

    def test_decimation_is_optional_and_reduces_triangles(self):
        source = vtk.vtkSphereSource()
        source.SetThetaResolution(24)
        source.SetPhiResolution(24)
        source.Update()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.stl"
            writer = vtk.vtkSTLWriter()
            writer.SetFileName(str(path))
            writer.SetInputConnection(source.GetOutputPort())
            self.assertEqual(writer.Write(), 1)
            original = load_mesh(path).GetMapper().GetInput().GetNumberOfCells()
            reduced = load_mesh(path, 0.5).GetMapper().GetInput().GetNumberOfCells()
            self.assertGreater(original, 0)
            self.assertGreater(reduced, 0)
            self.assertLess(reduced, original)

    def test_invalid_reduction(self):
        for value in (-0.1, 1, float("nan")):
            with self.assertRaises(ValueError):
                load_mesh(Path("unused.stl"), value)

    def test_motion_changes_view_and_object(self):
        renderer = vtk.vtkRenderer()
        window = vtk.vtkRenderWindow()
        window.SetSize(900, 700)
        window.AddRenderer(renderer)
        actor = vtk.vtkActor()
        renderer.AddActor(actor)
        camera = renderer.GetActiveCamera()
        camera.SetPosition(0, 0, 10)
        camera.SetFocalPoint(0, 0, 0)
        apply_motion(renderer, actor, "rotate", (0.1, 0.05))
        self.assertNotEqual(actor.GetOrientation(), (0.0, 0.0, 0.0))
        before_pan = camera.GetPosition()
        apply_motion(renderer, actor, "pan", (0.1, 0.0))
        self.assertNotEqual(camera.GetPosition(), before_pan)
        before_zoom = camera.GetDistance()
        apply_motion(renderer, actor, "zoom", (0.1,))
        self.assertLess(camera.GetDistance(), before_zoom)


if __name__ == "__main__":
    unittest.main()
