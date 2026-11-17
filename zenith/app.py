"""A desktop interface for the Zenith hand-controlled 3D viewer."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import vtk
from PyQt5 import QtCore, QtGui, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from .model import apply_motion, load_model
from .ork_importer import set_component_color
from .pose_recognition import DEFAULT_CALIBRATION, GestureMotion, GestureRecogniser, TrackingWorker
from .slicing import SliceControls


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "Zenith-logo.png"
STYLE_PATH = Path(__file__).resolve().parent / "styles" / "main.qss"

APPEARANCE_TYPES = {
    "bodytube": "Body tubes",
    "nosecone": "Nose cones",
    "innertube": "Inner tubes",
    "centeringring": "Centering rings",
    "bulkhead": "Bulkheads",
    "transition": "Transitions",
    "trapezoidfinset": "Fin sets",
    "ellipticalfinset": "Fin sets",
    "freeformfinset": "Fin sets",
}


def label(text: str, name: str = "") -> QtWidgets.QLabel:
    widget = QtWidgets.QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(True)
    return widget


class ZenithWindow(QtWidgets.QMainWindow):
    def __init__(self, initial_file: Path | None = None):
        super().__init__()
        self.setWindowTitle("Zenith | 3D control studio")
        self.setWindowIcon(QtGui.QIcon(str(LOGO_PATH)))
        self.resize(1200, 800)
        self.model_file: Path | None = None
        self.actor = None
        self.tracker = None
        self.worker = None
        self.motion = GestureMotion()
        self.sequence = 0
        self.generation = None
        self.stale = False
        self.calibration_process = None

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(24, 18, 24, 18)
        header = QtWidgets.QHBoxLayout()
        self.logo_label = QtWidgets.QLabel()
        self.logo_label.setObjectName("logo")
        self.logo_label.setAccessibleName("Zenith logo")
        self.logo_label.setPixmap(QtGui.QPixmap(str(LOGO_PATH)).scaled(
            48, 48, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        header.addWidget(self.logo_label)
        header.addWidget(label("ZENITH", "title"))
        subtitle = label("  /  3D CONTROL STUDIO", "muted")
        subtitle.setWordWrap(False)
        header.addWidget(subtitle)
        header.addStretch()
        formats = label("STL  ·  OPENROCKET  ·  HAND TRACKING", "muted")
        formats.setWordWrap(False)
        header.addWidget(formats)
        root.addLayout(header)
        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs)
        self.build_view_tab()
        self.build_settings_tab()
        self.build_calibration_tab()
        self.build_appearance_tab()
        self.build_shortcuts()
        QtWidgets.QApplication.instance().installEventFilter(self)
        self.statusBar().showMessage("Ready. Open an STL or OpenRocket file to begin.")

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_tracking)
        self.timer.start(30)
        self.vtk_widget.Initialize()
        if initial_file is not None:
            self.open_model(initial_file)

    def build_view_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        toolbar = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("Open model   Ctrl+O")
        self.open_button.setObjectName("primary")
        self.open_button.clicked.connect(self.choose_model)
        toolbar.addWidget(self.open_button)
        reset = QtWidgets.QPushButton("Reset view   R")
        reset.clicked.connect(self.reset_view)
        toolbar.addWidget(reset)
        screenshot = QtWidgets.QPushButton("Save screenshot")
        screenshot.clicked.connect(self.save_screenshot)
        toolbar.addWidget(screenshot)
        toolbar.addStretch()
        self.model_label = label("No model loaded", "muted")
        self.model_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        toolbar.addWidget(self.model_label)
        layout.addLayout(toolbar)
        self.vtk_widget = QVTKRenderWindowInteractor(tab)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.10, 0.10, 0.14)
        self.renderer.SetBackground2(0.20, 0.17, 0.25)
        self.renderer.GradientBackgroundOn()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
        self.vtk_widget.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        viewer_row = QtWidgets.QHBoxLayout()
        viewer_row.addWidget(self.vtk_widget, 1)
        self.slice_controls = SliceControls(self.render_view, tab)
        self.slice_controls.setMinimumWidth(230)
        self.slice_controls.setMaximumWidth(300)
        viewer_row.addWidget(self.slice_controls)
        layout.addLayout(viewer_row, 1)
        layout.addWidget(self.slice_controls.position_widget)
        self.tracking_status = label("Hand tracking is off. Start it in Controls.", "muted")
        layout.addWidget(self.tracking_status)
        layout.addWidget(label("Mouse: drag to orbit  ·  scroll to zoom  ·  middle drag to pan", "muted"))
        self.tabs.addTab(tab, "01   VIEWER")

    def slider_row(self, layout, title, minimum, maximum, value, formatter, description):
        layout.addWidget(label(title))
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        output = QtWidgets.QLabel(formatter(value))
        output.setMinimumWidth(55)
        slider.valueChanged.connect(lambda current: output.setText(formatter(current)))
        row.addWidget(slider)
        row.addWidget(output)
        layout.addLayout(row)
        layout.addWidget(label(description, "muted"))
        return slider

    def build_settings_tab(self):
        tab = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(tab)
        outer.addWidget(label("Make it feel right", "title"))
        outer.addWidget(label("Tune gesture response and mesh quality. Changes to gesture settings apply immediately.", "muted"))
        group = QtWidgets.QGroupBox("MOTION & PERFORMANCE")
        layout = QtWidgets.QVBoxLayout(group)
        self.smoothing = self.slider_row(layout, "Motion smoothing", 1, 100, 30,
                                         lambda v: f"{v / 100:.2f}",
                                         "Lower values reduce jitter but add lag; 1.00 disables smoothing.")
        self.stability = self.slider_row(layout, "Stable frames", 1, 20, 2, str,
                                         "Matching updates required before a gesture moves the model.")
        self.reduction = self.slider_row(layout, "Mesh reduction", 0, 95, 0,
                                         lambda v: f"{v}%",
                                         "Reduces triangles when the model is loaded. May remove detail.")
        reload_button = QtWidgets.QPushButton("Apply reduction to current model")
        reload_button.clicked.connect(self.reload_model)
        layout.addWidget(reload_button)
        self.smoothing.valueChanged.connect(self.update_motion_settings)
        self.stability.valueChanged.connect(self.update_motion_settings)
        outer.addWidget(group)
        controls = QtWidgets.QGroupBox("HAND TRACKING")
        controls_layout = QtWidgets.QVBoxLayout(controls)
        controls_layout.addWidget(label("Pinch to rotate  ·  two pinches to zoom  ·  fist to pan", "muted"))
        self.tracking_button = QtWidgets.QPushButton("Start hand tracking")
        self.tracking_button.setObjectName("primary")
        self.tracking_button.clicked.connect(self.toggle_tracking)
        controls_layout.addWidget(self.tracking_button)
        self.preview = label("Camera preview appears here when tracking is active.", "muted")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumHeight(180)
        controls_layout.addWidget(self.preview)
        outer.addWidget(controls)
        outer.addStretch()
        self.tabs.addTab(tab, "02   CONTROLS")

    def build_calibration_tab(self):
        tab = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(tab)
        outer.addWidget(label("Your hands, your calibration", "title"))
        outer.addWidget(label("Choose where calibration samples are stored, then use the camera to teach the three poses.", "muted"))
        group = QtWidgets.QGroupBox("CAMERA & FILES")
        form = QtWidgets.QFormLayout(group)
        self.calibration_path = QtWidgets.QLineEdit(str(DEFAULT_CALIBRATION))
        self.model_path = QtWidgets.QLineEdit(str(ASSETS_DIR / "hand_landmarker.task"))
        self.camera_index = QtWidgets.QSpinBox()
        self.camera_index.setRange(0, 99)
        form.addRow("Calibration file", self.path_row(self.calibration_path, self.choose_calibration))
        form.addRow("Hand landmarker", self.path_row(self.model_path, self.choose_landmarker))
        form.addRow("Camera index", self.camera_index)
        outer.addWidget(group)
        guide = QtWidgets.QGroupBox("RECALIBRATION")
        guide_layout = QtWidgets.QVBoxLayout(guide)
        guide_layout.addWidget(label("1. Show exactly one hand to the camera.\n"
                                     "2. In the camera window, hold 1 for open, 2 for pinch and 3 for fist until each reaches 30 samples.\n"
                                     "3. Press T to train and save, or Q / Esc to cancel without replacing the file."))
        guide_layout.addWidget(label("Samples contain hand landmark-derived data. Keep your calibration file private.", "muted"))
        self.calibrate_button = QtWidgets.QPushButton("Recalibrate with camera")
        self.calibrate_button.setObjectName("primary")
        self.calibrate_button.clicked.connect(self.start_calibration)
        guide_layout.addWidget(self.calibrate_button)
        self.calibration_status = label("", "muted")
        guide_layout.addWidget(self.calibration_status)
        outer.addWidget(guide)
        outer.addStretch()
        self.calibration_path.textChanged.connect(self.refresh_calibration_status)
        self.refresh_calibration_status()
        self.tabs.addTab(tab, "03   CALIBRATION")

    def build_appearance_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.addWidget(label("Model appearance", "title"))
        layout.addWidget(label(
            "Choose a type to change all its colors, or expand it to change individual components. "
            "STL files have one color for the whole model.",
            "muted",
        ))
        self.appearance_list = QtWidgets.QTreeWidget()
        self.appearance_list.setHeaderHidden(True)
        self.appearance_list.currentItemChanged.connect(self.update_appearance_selection)
        layout.addWidget(self.appearance_list)
        self.appearance_button = QtWidgets.QPushButton("Change color")
        self.appearance_button.clicked.connect(self.choose_component_color)
        self.appearance_button.setEnabled(False)
        layout.addWidget(self.appearance_button)
        layout.addWidget(label("Colors are for this viewing session and are not saved to the model file.", "muted"))
        self.tabs.addTab(tab, "04   APPEARANCE")

    def refresh_appearance(self):
        self.appearance_list.clear()
        if self.actor is None:
            return
        components = getattr(self.actor, "zenith_components", None)
        if components is None:
            color = QtGui.QColor.fromRgbF(*self.actor.GetProperty().GetColor())
            item = QtWidgets.QTreeWidgetItem(self.appearance_list, ["Whole model"])
            self.set_appearance_color(item, color)
        else:
            groups = {}
            for index, component in enumerate(components):
                group_name = APPEARANCE_TYPES.get(component.tag, component.tag)
                if group_name not in groups:
                    groups[group_name] = QtWidgets.QTreeWidgetItem(self.appearance_list, [group_name])
                    groups[group_name].setData(0, QtCore.Qt.UserRole + 2, group_name)
                item = QtWidgets.QTreeWidgetItem(groups[group_name], [component.name])
                item.setData(0, QtCore.Qt.UserRole + 1, index)
                self.set_appearance_color(item, QtGui.QColor(*component.color))
            for group in groups.values():
                self.update_appearance_group(group)
        if self.appearance_list.topLevelItemCount():
            self.appearance_list.setCurrentItem(self.appearance_list.topLevelItem(0))

    @staticmethod
    def set_appearance_color(item, color):
        swatch = QtGui.QPixmap(20, 20)
        swatch.fill(color)
        item.setIcon(0, QtGui.QIcon(swatch))
        item.setData(0, QtCore.Qt.UserRole, color)

    def update_appearance_group(self, group):
        colors = [group.child(i).data(0, QtCore.Qt.UserRole) for i in range(group.childCount())]
        self.set_appearance_color(group, colors[0])
        mixed = any(color != colors[0] for color in colors[1:])
        if mixed:
            group.setIcon(0, QtGui.QIcon())
        name = group.data(0, QtCore.Qt.UserRole + 2)
        group.setText(0, f"{name} (mixed)" if mixed else name)
        group.setToolTip(0, "Mixed colors" if mixed else "")

    def update_appearance_selection(self, current, previous):
        self.appearance_button.setEnabled(current is not None)

    def choose_component_color(self):
        item = self.appearance_list.currentItem()
        if self.actor is None or item is None:
            return
        color = QtWidgets.QColorDialog.getColor(item.data(0, QtCore.Qt.UserRole), self, "Choose component color")
        if not color.isValid():
            return
        components = getattr(self.actor, "zenith_components", None)
        if components is None:
            self.actor.GetProperty().SetColor(color.redF(), color.greenF(), color.blueF())
            self.set_appearance_color(item, color)
        else:
            items = [item.child(i) for i in range(item.childCount())] if item.childCount() else [item]
            for child in items:
                index = child.data(0, QtCore.Qt.UserRole + 1)
                set_component_color(self.actor, components[index], (color.red(), color.green(), color.blue()))
                self.set_appearance_color(child, color)
            self.update_appearance_group(item.parent() or item)
        self.render_view()

    @staticmethod
    def path_row(edit, callback):
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit)
        button = QtWidgets.QPushButton("Browse…")
        button.clicked.connect(callback)
        layout.addWidget(button)
        return row

    def build_shortcuts(self):
        for key, callback in (("Ctrl+O", self.choose_model), ("Ctrl+Q", self.close),
                              ("Ctrl+S", self.save_screenshot), ("R", self.reset_view),
                              ("Ctrl+1", lambda: self.tabs.setCurrentIndex(0)),
                              ("Ctrl+2", lambda: self.tabs.setCurrentIndex(1)),
                              ("Ctrl+3", lambda: self.tabs.setCurrentIndex(2)),
                              ("Ctrl+4", lambda: self.tabs.setCurrentIndex(3))):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(callback)

    def choose_model(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open 3D model", str(ASSETS_DIR), "3D models (*.stl *.ork);;STL (*.stl);;OpenRocket (*.ork)")
        if filename:
            self.open_model(Path(filename))

    def open_model(self, path):
        try:
            if path.suffix.lower() not in (".stl", ".ork"):
                raise ValueError("Choose an STL or OpenRocket .ork file.")
            actor = load_model(path, self.reduction.value() / 100)
        except (OSError, RuntimeError, ValueError) as exc:
            self.show_error("Could not open model", exc)
            return False
        if self.actor is not None:
            self.renderer.RemoveActor(self.actor)
        self.actor = actor
        self.model_file = path
        self.renderer.AddActor(actor)
        self.slice_controls.set_model(actor)
        self.refresh_appearance()
        self.model_label.setText(path.name)
        self.model_label.setToolTip(str(path))
        self.reset_view()
        self.statusBar().showMessage(f"Loaded {path}", 8000)
        return True

    def reload_model(self):
        if self.model_file is None:
            self.statusBar().showMessage("Open a model first.", 5000)
        else:
            old_components = getattr(self.actor, "zenith_components", None)
            colors = ([component.color for component in old_components] if old_components is not None
                      else [self.actor.GetProperty().GetColor()])
            old_keys = [(component.name, component.tag) for component in old_components] if old_components is not None else None
            if self.open_model(self.model_file):
                components = getattr(self.actor, "zenith_components", None)
                keys = [(component.name, component.tag) for component in components] if components is not None else None
                if keys == old_keys and (components is None or len(colors) == len(components)):
                    for row, color in enumerate(colors):
                        if components is None:
                            self.actor.GetProperty().SetColor(*color)
                        else:
                            set_component_color(self.actor, components[row], color)
                    self.refresh_appearance()
                    self.render_view()

    def reset_view(self):
        if self.actor is not None:
            self.actor.SetOrientation(0, 0, 0)
            self.renderer.ResetCamera()
            self.renderer.ResetCameraClippingRange()
            self.slice_controls.update_slice()

    def render_view(self):
        self.vtk_widget.GetRenderWindow().Render()

    def eventFilter(self, watched, event):
        if (event.type() == QtCore.QEvent.KeyPress
                and event.modifiers() == QtCore.Qt.NoModifier
                and event.key() in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right)
                and self.tabs.currentIndex() == 0
                and self.slice_controls.position_widget.isEnabled()
                and isinstance(watched, QtWidgets.QWidget)
                and not isinstance(watched, (QtWidgets.QComboBox, QtWidgets.QLineEdit))
                and (watched is self.tabs.widget(0) or self.tabs.widget(0).isAncestorOf(watched))):
            slider = self.slice_controls.slider
            direction = -1 if event.key() == QtCore.Qt.Key_Left else 1
            slider.setValue(slider.value() + direction * slider.singleStep())
            return True
        return super().eventFilter(watched, event)

    def save_screenshot(self):
        if self.actor is None:
            self.statusBar().showMessage("Open a model before saving a screenshot.", 5000)
            return
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save screenshot", "zenith.png", "PNG image (*.png)")
        if filename:
            try:
                if not filename.lower().endswith(".png"):
                    filename += ".png"
                capture = vtk.vtkWindowToImageFilter()
                capture.SetInput(self.vtk_widget.GetRenderWindow())
                capture.ReadFrontBufferOff()
                capture.Update()
                writer = vtk.vtkPNGWriter()
                writer.SetFileName(filename)
                writer.SetInputConnection(capture.GetOutputPort())
                writer.Write()
                if writer.GetErrorCode() != 0:
                    raise OSError(f"VTK could not write the image (error {writer.GetErrorCode()}).")
                self.statusBar().showMessage(f"Screenshot saved to {filename}", 8000)
            except (OSError, RuntimeError) as exc:
                self.show_error("Could not save screenshot", exc)

    def choose_calibration(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Choose calibration file", self.calibration_path.text(), "JSON files (*.json)")
        if filename:
            self.calibration_path.setText(filename)

    def choose_landmarker(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose hand landmarker", self.model_path.text(), "MediaPipe model (*.task)")
        if filename:
            self.model_path.setText(filename)

    def refresh_calibration_status(self):
        path = self.calibration_path.text().strip()
        self.calibration_status.setText(
            "Saved file found. It will be validated when tracking starts." if path and Path(path).is_file()
            else "No saved calibration at this path. Recalibrate before starting tracking.")

    def update_motion_settings(self):
        self.motion = GestureMotion(self.smoothing.value() / 100, self.stability.value())

    def toggle_tracking(self):
        if self.worker is not None:
            self.stop_tracking()
        else:
            self.start_tracking()

    def start_tracking(self):
        if self.calibration_process is not None:
            self.show_error("Camera in use", "Wait for calibration to finish first.")
            return
        tracker = None
        try:
            if not self.model_path.text().strip() or not self.calibration_path.text().strip():
                raise ValueError("Choose both a hand landmarker and a calibration file.")
            tracker = GestureRecogniser(Path(self.model_path.text().strip()), self.camera_index.value())
            tracker.load_calibration(Path(self.calibration_path.text().strip()))
            worker = TrackingWorker(tracker)
            worker.start()
        except (OSError, RuntimeError, ValueError) as exc:
            if tracker is not None:
                tracker.close()
            self.show_error("Could not start hand tracking", exc)
            return
        self.tracker, self.worker = tracker, worker
        self.sequence, self.generation, self.stale = 0, None, False
        self.motion.reset()
        self.tracking_button.setText("Stop hand tracking")
        self.tracking_status.setText("Hand tracking active.")

    def stop_tracking(self):
        if self.worker is None:
            return True
        try:
            self.worker.stop()
        except RuntimeError as exc:
            self.show_error("Could not stop hand tracking", exc)
            return False
        self.tracker.close()
        self.worker = self.tracker = None
        self.motion.reset()
        self.tracking_button.setText("Start hand tracking")
        self.tracking_status.setText("Hand tracking is off.")
        self.preview.clear()
        self.preview.setText("Camera preview appears here when tracking is active.")
        return True

    def update_tracking(self):
        if self.worker is None:
            return
        try:
            snapshot = self.worker.latest()
            if snapshot is None:
                return
            if time.monotonic() - snapshot.captured_at > 0.35:
                if not self.stale:
                    self.motion.reset()
                    self.stale = True
                    self.tracking_status.setText("Tracking stalled — motion paused.")
                return
            if snapshot.sequence == self.sequence:
                return
            self.sequence = snapshot.sequence
            if self.stale or snapshot.generation != self.generation:
                self.motion.reset()
            self.stale = False
            self.generation = snapshot.generation
            result = self.motion.update(snapshot.hands)
            if result and self.actor is not None:
                apply_motion(self.renderer, self.actor, *result)
                self.slice_controls.update_slice()
                if self.slice_controls.actor is not self.actor:
                    self.render_view()
            mode = result[0] if result else "idle"
            self.tracking_status.setText(f"Tracking: {mode}  ·  {snapshot.fps:.1f} FPS  ·  {snapshot.tracking_ms:.0f} ms")
            frame = snapshot.frame.copy()
            self.tracker.draw(frame, snapshot.hands)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            image = QtGui.QImage(rgb.data, width, height, rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
            self.preview.setPixmap(QtGui.QPixmap.fromImage(image).scaled(
                self.preview.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
        except (OSError, RuntimeError, ValueError) as exc:
            if not self.stop_tracking():
                self.timer.stop()
            self.show_error("Hand tracking failed", exc)

    def start_calibration(self):
        if self.calibration_process is not None:
            return
        if not self.model_path.text().strip() or not self.calibration_path.text().strip():
            self.show_error("Cannot calibrate", "Choose both a hand landmarker and a calibration file.")
            return
        if not self.stop_tracking():
            return
        process = QtCore.QProcess(self)
        process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        process.setWorkingDirectory(str(PROJECT_ROOT))
        process.finished.connect(self.calibration_finished)
        process.errorOccurred.connect(self.calibration_process_error)
        self.calibration_process = process
        self.calibrate_button.setEnabled(False)
        self.tracking_button.setEnabled(False)
        self.calibration_status.setText("Calibration running in the camera window. Press Q there to cancel.")
        process.start(sys.executable, ["-m", "zenith.calibrate_gui", "--model",
                                       self.model_path.text().strip(), "--camera",
                                       str(self.camera_index.value()), "--calibration",
                                       self.calibration_path.text().strip()])

    def calibration_process_error(self, error):
        if error == QtCore.QProcess.FailedToStart and self.calibration_process is not None:
            message = self.calibration_process.errorString()
            self.calibration_process.deleteLater()
            self.calibration_process = None
            self.calibrate_button.setEnabled(True)
            self.tracking_button.setEnabled(True)
            self.refresh_calibration_status()
            self.show_error("Could not start calibration", message)

    def calibration_finished(self, exit_code, exit_status):
        process = self.calibration_process
        if process is None:
            return
        output = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace").strip()
        process.deleteLater()
        self.calibration_process = None
        self.calibrate_button.setEnabled(True)
        self.tracking_button.setEnabled(True)
        self.refresh_calibration_status()
        if exit_status != QtCore.QProcess.NormalExit or exit_code not in (0, 2):
            self.show_error("Calibration failed", output or f"Process exited with code {exit_code}.")
        elif exit_code == 2:
            self.statusBar().showMessage("Calibration cancelled; existing file unchanged.", 8000)
        else:
            self.statusBar().showMessage("Calibration saved. Start tracking to use it.", 8000)

    def show_error(self, title, error):
        self.statusBar().showMessage(f"{title}: {error}", 10000)
        QtWidgets.QMessageBox.critical(self, title, str(error))

    def closeEvent(self, event):
        if self.calibration_process is not None:
            QtWidgets.QMessageBox.warning(self, "Calibration in progress",
                                          "Finish or cancel calibration in the camera window before closing.")
            event.ignore()
            return
        if not self.stop_tracking():
            event.ignore()
            return
        self.timer.stop()
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self.vtk_widget.Finalize()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_file", nargs="?", type=Path, help="Optional STL or OpenRocket model")
    args = parser.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE_PATH.read_text(encoding="utf-8"))
    window = ZenithWindow(args.model_file)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
