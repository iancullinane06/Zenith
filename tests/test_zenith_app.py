import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import vtk
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from vtk.util.numpy_support import vtk_to_numpy

from zenith.pose_recognition import Hand
from zenith.app import STYLE_PATH, ZenithWindow


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = ZenithWindow()
        self.window.timer.stop()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def test_logo_is_shown_and_used_as_window_icon(self):
        self.assertFalse(self.window.logo_label.pixmap().isNull())
        self.assertEqual(self.window.logo_label.pixmap().size(), QtCore.QSize(48, 48))
        self.assertFalse(self.window.windowIcon().isNull())

    def test_tabs_sliders_and_model_replacement(self):
        self.assertEqual(self.window.tabs.count(), 4)
        self.window.smoothing.setValue(60)
        self.window.stability.setValue(4)
        self.assertEqual(self.window.motion.smoothing, 0.6)
        self.assertEqual(self.window.motion.stable_frames, 4)
        first = vtk.vtkActor()
        second = vtk.vtkActor()
        with patch("zenith.app.load_model", side_effect=[first, ValueError("bad mesh"), second]) as loader:
            with patch.object(self.window, "show_error") as error:
                self.assertTrue(self.window.open_model(Path("first.stl")))
                self.window.reduction.setValue(50)
                self.assertFalse(self.window.open_model(Path("broken.ork")))
                self.assertIs(self.window.actor, first)
                self.assertEqual(self.window.model_file, Path("first.stl"))
                error.assert_called_once()
                self.window.reload_model()
                self.assertIs(self.window.actor, second)
                self.assertEqual(loader.call_args.args, (Path("first.stl"), 0.5))
                self.assertEqual(self.window.renderer.GetActors().GetNumberOfItems(), 1)

    def test_appearance_changes_component_color_and_survives_reload(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><name>Body</name><length>0.3</length><radius>0.02</radius><thickness>0.001</thickness>
          </bodytube>
          <nosecone><name>Nose</name><length>0.1</length><aftradius>0.02</aftradius></nosecone>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            path.write_text(xml, encoding="utf-8")
            self.assertTrue(self.window.open_model(path))
            appearance = self.window.appearance_list
            self.assertEqual([appearance.topLevelItem(i).text(0)
                              for i in range(appearance.topLevelItemCount())], ["Body tubes", "Nose cones"])
            self.window.renderer.GetActiveCamera().Azimuth(45)
            self.window.renderer.GetActiveCamera().Elevation(30)
            self.window.render_view()
            self.window.slice_controls.plane_buttons[0].click()

            def image():
                capture = vtk.vtkWindowToImageFilter()
                capture.SetInput(self.window.vtk_widget.GetRenderWindow())
                capture.ReadFrontBufferOff()
                capture.Update()
                return vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).copy()

            before = image()
            color = QtGui.QColor(12, 34, 56)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=color):
                self.window.appearance_button.click()
            self.assertGreater(np.count_nonzero(before != image()), 100)
            component = self.window.actor.zenith_components[0]
            colors = self.window.actor.GetMapper().GetInput().GetCellData().GetScalars()
            self.assertEqual(colors.GetTuple3(component.start), (12, 34, 56))
            self.assertEqual(self.window.actor.GetMapper().GetNumberOfClippingPlanes(), 1)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=QtGui.QColor()):
                self.window.appearance_button.click()
            self.assertEqual(component.color, (12, 34, 56))
            self.window.reduction.setValue(50)
            self.window.reload_model()
            component = self.window.actor.zenith_components[0]
            colors = self.window.actor.GetMapper().GetInput().GetCellData().GetScalars()
            self.assertEqual(component.color, (12, 34, 56))
            self.assertEqual(colors.GetTuple3(component.start), (12, 34, 56))
            self.assertEqual(self.window.actor.GetMapper().GetNumberOfClippingPlanes(), 1)
            self.assertEqual(appearance.topLevelItem(0).data(0, QtCore.Qt.UserRole), color)

    def test_appearance_groups_and_individual_colors_survive_reload(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><name>Upper</name><length>0.3</length><radius>0.02</radius><thickness>0.001</thickness></bodytube>
          <bodytube><name>Lower</name><length>0.2</length><radius>0.02</radius><thickness>0.001</thickness></bodytube>
          <nosecone><name>Nose</name><length>0.1</length><aftradius>0.02</aftradius></nosecone>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rocket.ork"
            path.write_text(xml, encoding="utf-8")
            self.assertTrue(self.window.open_model(path))
            appearance = self.window.appearance_list
            group = appearance.topLevelItem(0)
            self.assertEqual(group.text(0), "Body tubes")
            self.assertFalse(group.isExpanded())
            self.assertEqual([group.child(i).text(0) for i in range(group.childCount())], ["Upper", "Lower"])
            group_color = QtGui.QColor(20, 40, 60)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=group_color):
                self.window.appearance_button.click()
            components = self.window.actor.zenith_components
            self.assertEqual([c.color for c in components], [(20, 40, 60), (20, 40, 60), (70, 145, 235)])
            scalars = self.window.actor.GetMapper().GetInput().GetCellData().GetScalars()
            for component in components[:2]:
                self.assertEqual(scalars.GetTuple3(component.start), (20, 40, 60))

            group.setExpanded(True)
            appearance.setCurrentItem(group.child(1))
            individual_color = QtGui.QColor(90, 80, 70)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=individual_color):
                self.window.appearance_button.click()
            self.assertEqual([c.color for c in components[:2]], [(20, 40, 60), (90, 80, 70)])
            self.assertEqual(group.toolTip(0), "Mixed colors")
            self.assertEqual(group.text(0), "Body tubes (mixed)")
            self.assertTrue(group.icon(0).isNull())
            self.window.reduction.setValue(50)
            self.window.reload_model()
            components = self.window.actor.zenith_components
            self.assertEqual([c.color for c in components[:2]], [(20, 40, 60), (90, 80, 70)])
            group = appearance.topLevelItem(0)
            self.assertEqual(group.toolTip(0), "Mixed colors")
            self.assertEqual(group.child(1).data(0, QtCore.Qt.UserRole), individual_color)
            appearance.setCurrentItem(group)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=group_color):
                self.window.appearance_button.click()
            self.assertEqual([c.color for c in components[:2]], [(20, 40, 60), (20, 40, 60)])
            self.assertEqual(group.toolTip(0), "")
            self.assertEqual(group.text(0), "Body tubes")
            self.assertFalse(group.icon(0).isNull())

    def test_appearance_groups_different_fin_shapes(self):
        xml = """<openrocket><rocket><subcomponents><stage><subcomponents>
          <bodytube><length>0.4</length><radius>0.05</radius><thickness>0.002</thickness>
            <subcomponents>
              <trapezoidfinset><name>Trapezoid</name><thickness>0.003</thickness>
                <rootchord>0.1</rootchord><tipchord>0.05</tipchord>
                <sweeplength>0.03</sweeplength><height>0.05</height>
              </trapezoidfinset>
              <ellipticalfinset><name>Elliptical</name><thickness>0.003</thickness>
                <rootchord>0.1</rootchord><height>0.05</height>
              </ellipticalfinset>
            </subcomponents>
          </bodytube>
        </subcomponents></stage></subcomponents></rocket></openrocket>"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fins.ork"
            path.write_text(xml, encoding="utf-8")
            self.assertTrue(self.window.open_model(path))
            appearance = self.window.appearance_list
            group = appearance.topLevelItem(1)
            self.assertEqual(group.text(0), "Fin sets")
            self.assertEqual([group.child(i).text(0) for i in range(group.childCount())],
                             ["Trapezoid", "Elliptical"])
            appearance.setCurrentItem(group)
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=QtGui.QColor(1, 2, 3)):
                self.window.appearance_button.click()
            self.assertEqual([c.color for c in self.window.actor.zenith_components],
                             [(150, 150, 155), (1, 2, 3), (1, 2, 3)])

    def test_appearance_for_stl_and_model_replacement(self):
        source = vtk.vtkCubeSource()
        source.Update()
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.stl"
            second = Path(directory) / "second.stl"
            writer = vtk.vtkSTLWriter()
            writer.SetInputData(source.GetOutput())
            for path in (first, second):
                writer.SetFileName(str(path))
                self.assertEqual(writer.Write(), 1)
            self.assertFalse(self.window.appearance_button.isEnabled())
            self.assertTrue(self.window.open_model(first))
            self.assertEqual(self.window.appearance_list.topLevelItem(0).text(0), "Whole model")
            with patch.object(QtWidgets.QColorDialog, "getColor", return_value=QtGui.QColor(255, 0, 0)):
                self.window.appearance_button.click()
            self.assertEqual(self.window.actor.GetProperty().GetColor(), (1, 0, 0))
            self.window.reload_model()
            self.assertEqual(self.window.actor.GetProperty().GetColor(), (1, 0, 0))
            self.assertTrue(self.window.open_model(second))
            self.assertEqual(self.window.actor.GetProperty().GetColor(), (0.35, 0.72, 0.95))

    def test_real_model_and_screenshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.stl"
            source = vtk.vtkSphereSource()
            writer = vtk.vtkSTLWriter()
            writer.SetFileName(str(path))
            writer.SetInputConnection(source.GetOutputPort())
            self.assertEqual(writer.Write(), 1)
            self.assertTrue(self.window.open_model(path))
            screenshot = Path(directory) / "view.png"
            with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(screenshot), "")):
                self.window.save_screenshot()
            self.assertTrue(screenshot.is_file())
            self.assertGreater(screenshot.stat().st_size, 0)

    def test_slicing_planes_direction_rotation_and_model_replacement(self):
        source = vtk.vtkCubeSource()
        source.SetBounds(-2, 4, -3, 5, -4, 6)
        source.Update()

        def actor():
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(source.GetOutput())
            result = vtk.vtkActor()
            result.SetMapper(mapper)
            return result

        first, second = actor(), actor()
        controls = self.window.slice_controls
        with patch("zenith.app.load_model", side_effect=[first, second]):
            self.window.open_model(Path("first.stl"))
            for axis, coordinate in enumerate((1, 1, 1)):
                controls.plane_buttons[axis].click()
                self.assertEqual(first.GetMapper().GetNumberOfClippingPlanes(), 1)
                origin = controls.plane.GetOrigin()
                normal = controls.plane.GetNormal()
                self.assertAlmostEqual(origin[axis], coordinate)
                self.assertAlmostEqual(normal[axis], 1)
            controls.slider.setValue(750)
            self.assertAlmostEqual(controls.plane.GetOrigin()[2], 3.5)
            controls.plane_buttons[2].click()
            self.assertAlmostEqual(controls.plane.GetNormal()[2], -1)
            first.RotateY(90)
            controls.update_slice()
            self.assertAlmostEqual(controls.plane.GetOrigin()[0], 3.5)
            self.assertAlmostEqual(controls.plane.GetNormal()[0], -1)
            data_plane = [0.0] * 4
            first.GetMapper().GetClippingPlaneInDataCoords(first.GetMatrix(), 0, data_plane)
            for actual, expected in zip(data_plane, (0, 0, -1, 3.5)):
                self.assertAlmostEqual(actual, expected)
            self.window.reset_view()
            self.assertAlmostEqual(controls.plane.GetNormal()[2], -1)
            self.window.open_model(Path("second.stl"))
            self.assertEqual(first.GetMapper().GetNumberOfClippingPlanes(), 0)
            self.assertEqual(second.GetMapper().GetNumberOfClippingPlanes(), 1)
            controls.reset()
            self.assertEqual(second.GetMapper().GetNumberOfClippingPlanes(), 0)
            self.assertEqual(controls.slider.value(), 500)

    def test_slice_buttons_cycle_and_switch_planes(self):
        stylesheet = self.app.styleSheet()
        self.addCleanup(self.app.setStyleSheet, stylesheet)
        self.app.setStyleSheet(STYLE_PATH.read_text(encoding="utf-8"))
        source = vtk.vtkCubeSource()
        source.Update()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(source.GetOutput())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        controls = self.window.slice_controls
        self.assertFalse(controls.isEnabled())
        self.assertFalse(controls.position_widget.isEnabled())
        with patch("zenith.app.load_model", return_value=actor):
            self.window.open_model(Path("cube.stl"))

        for axis, button in controls.plane_buttons.items():
            self.assertEqual(button.property("sliceState"), "off")
            self.assertEqual(button.palette().color(QtGui.QPalette.Button).name(), "#484852")
            button.click()
            self.assertEqual(button.property("sliceState"), "active")
            self.assertEqual(button.palette().color(QtGui.QPalette.Button).name(), "#8556d5")
            self.assertTrue(controls.position_widget.isEnabled())
            self.assertEqual(mapper.GetNumberOfClippingPlanes(), 1)
            self.assertAlmostEqual(controls.plane.GetNormal()[axis], 1)
            button.click()
            self.assertEqual(button.property("sliceState"), "reversed")
            self.assertEqual(button.palette().color(QtGui.QPalette.Button).name(), "#d7782d")
            self.assertAlmostEqual(controls.plane.GetNormal()[axis], -1)
            button.click()
            self.assertEqual(button.property("sliceState"), "off")
            self.assertEqual(button.palette().color(QtGui.QPalette.Button).name(), "#484852")
            self.assertFalse(controls.position_widget.isEnabled())
            self.assertEqual(mapper.GetNumberOfClippingPlanes(), 0)

        controls.plane_buttons[2].click()
        controls.plane_buttons[2].click()
        controls.plane_buttons[1].click()
        self.assertEqual(controls.plane_buttons[2].property("sliceState"), "off")
        self.assertEqual(controls.plane_buttons[1].property("sliceState"), "active")
        self.assertAlmostEqual(controls.plane.GetNormal()[1], 1)
        self.assertEqual(mapper.GetNumberOfClippingPlanes(), 1)
        controls.reset()
        self.assertEqual(controls.plane_buttons[1].property("sliceState"), "off")
        self.assertFalse(controls.position_widget.isEnabled())

    def test_slice_arrow_keys_only_in_viewer(self):
        source = vtk.vtkCubeSource()
        source.Update()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(source.GetOutput())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        with patch("zenith.app.load_model", return_value=actor):
            self.window.open_model(Path("cube.stl"))
        controls = self.window.slice_controls
        controls.plane_buttons[0].click()
        QtTest.QTest.keyClick(self.window.vtk_widget, QtCore.Qt.Key_Right)
        self.assertEqual(controls.slider.value(), 510)
        QtTest.QTest.keyClick(controls.slider, QtCore.Qt.Key_Left)
        self.assertEqual(controls.slider.value(), 500)
        self.window.tabs.setCurrentIndex(1)
        QtTest.QTest.keyClick(self.window.smoothing, QtCore.Qt.Key_Right)
        self.assertEqual(controls.slider.value(), 500)
        controls.reset()

    def test_slicing_changes_rendered_geometry(self):
        source = vtk.vtkCubeSource()
        source.Update()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(source.GetOutput())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        with patch("zenith.app.load_model", return_value=actor):
            self.window.open_model(Path("cube.stl"))
        self.window.renderer.GetActiveCamera().Azimuth(35)
        self.window.renderer.GetActiveCamera().Elevation(25)
        self.window.render_view()

        def image():
            capture = vtk.vtkWindowToImageFilter()
            capture.SetInput(self.window.vtk_widget.GetRenderWindow())
            capture.ReadFrontBufferOff()
            capture.Update()
            return vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).copy()

        original = image()
        controls = self.window.slice_controls
        for axis in range(3):
            controls.plane_buttons[axis].click()
            clipped = image()
            self.assertGreater(np.count_nonzero(original != clipped), 100)
            controls.plane_buttons[axis].click()
            reversed_image = image()
            self.assertGreater(np.count_nonzero(clipped != reversed_image), 100)

    def test_tracking_applies_motion_and_resets_after_stall(self):
        class Worker:
            def __init__(self):
                self.snapshot = None

            def latest(self):
                return self.snapshot

            def stop(self):
                pass

        class Tracker:
            def draw(self, frame, hands):
                pass

            def close(self):
                pass

        self.window.actor = vtk.vtkActor()
        self.window.renderer.AddActor(self.window.actor)
        self.window.worker, self.window.tracker = Worker(), Tracker()
        self.window.stability.setValue(1)
        for sequence, x in ((1, 0.2), (2, 0.25)):
            self.window.worker.snapshot = SimpleNamespace(
                captured_at=time.monotonic(), sequence=sequence, generation=1,
                hands=[Hand("Left", "pinch", (x, 0.3), [])],
                frame=np.zeros((20, 20, 3), dtype=np.uint8), fps=30, tracking_ms=10)
            self.window.update_tracking()
        self.assertNotEqual(self.window.actor.GetOrientation(), (0.0, 0.0, 0.0))
        self.window.worker.snapshot.captured_at = time.monotonic() - 1
        self.window.update_tracking()
        self.assertTrue(self.window.stale)
        self.assertIsNone(self.window.motion.key)
        self.assertIn("stalled", self.window.tracking_status.text())

    def test_calibration_failure_is_reported_and_controls_reenabled(self):
        self.window.model_path.setText(str(Path(tempfile.gettempdir()) / "no-such-landmarker.task"))
        with patch.object(self.window, "show_error") as error:
            self.window.start_calibration()
            deadline = time.monotonic() + 20
            while self.window.calibration_process is not None and time.monotonic() < deadline:
                self.app.processEvents(QtCore.QEventLoop.AllEvents, 100)
                time.sleep(0.01)
            self.assertIsNone(self.window.calibration_process)
            self.assertTrue(self.window.calibrate_button.isEnabled())
            self.assertTrue(self.window.tracking_button.isEnabled())
            error.assert_called_once()
            self.assertIn("MediaPipe model not found", str(error.call_args))

    def test_empty_calibration_path_does_not_open_camera(self):
        self.window.calibration_path.clear()
        with patch.object(self.window, "show_error") as error, patch("zenith.app.GestureRecognizer") as tracker:
            self.window.start_tracking()
            error.assert_called_once()
            tracker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
