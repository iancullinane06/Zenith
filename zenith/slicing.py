"""Model-space clipping controls for the desktop viewer."""

import vtk
from PyQt5 import QtCore, QtWidgets


class SliceControls(QtWidgets.QGroupBox):
    def __init__(self, render, parent=None):
        super().__init__("MODEL SLICING", parent)
        self.render = render
        self.actor = None
        self.plane = vtk.vtkPlane()
        self.active_axis = None
        self.reversed = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Select a slicing plane"))
        self.plane_buttons = {}
        for name, axis in (("XY", 2), ("XZ", 1), ("ZY", 0)):
            button = QtWidgets.QPushButton(name)
            button.setObjectName("slicePlane")
            button.setMinimumHeight(55)
            button.setToolTip("Click to slice, reverse the visible side, or turn slicing off.")
            button.clicked.connect(lambda checked, selected=axis: self.select_plane(selected))
            self.plane_buttons[axis] = button
            layout.addWidget(button)
        self.update_buttons()
        self.reset_button = QtWidgets.QPushButton("Reset slice")
        layout.addWidget(self.reset_button)
        description = QtWidgets.QLabel(
            "Click a plane to slice, reverse, or turn it off. "
            "The plane follows the model and does not modify the file."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        layout.addStretch()

        self.position_widget = QtWidgets.QWidget()
        position_layout = QtWidgets.QHBoxLayout(self.position_widget)
        position_layout.setContentsMargins(0, 0, 0, 0)
        position_layout.addWidget(QtWidgets.QLabel("Slice position"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        self.slider.setSingleStep(10)
        position_layout.addWidget(self.slider, 1)
        self.position_label = QtWidgets.QLabel()
        self.position_label.setMinimumWidth(80)
        position_layout.addWidget(self.position_label)
        hint = QtWidgets.QLabel("Left / Right")
        position_layout.addWidget(hint)

        self.slider.valueChanged.connect(self.update_slice)
        self.reset_button.clicked.connect(self.reset)
        self.set_model(None)

    def set_model(self, actor):
        if self.actor is not None and self.actor.GetMapper() is not None:
            self.remove_plane(self.actor.GetMapper())
        self.actor = actor
        available = actor is not None and actor.GetMapper() is not None
        self.setEnabled(available)
        self.update_slice()

    def select_plane(self, axis):
        if self.active_axis != axis:
            self.active_axis = axis
            self.reversed = False
        elif not self.reversed:
            self.reversed = True
        else:
            self.active_axis = None
            self.reversed = False
        self.update_buttons()
        self.update_slice()

    def update_buttons(self):
        for axis, button in self.plane_buttons.items():
            state = "off"
            if axis == self.active_axis:
                state = "reversed" if self.reversed else "active"
            button.setProperty("sliceState", state)
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    def reset(self):
        self.active_axis = None
        self.reversed = False
        self.update_buttons()
        self.slider.setValue(500)
        self.update_slice()

    def update_slice(self, *_):
        available = self.actor is not None and self.actor.GetMapper() is not None
        active = available and self.active_axis is not None
        self.position_widget.setEnabled(active)
        if not available:
            self.position_label.setText("--")
            return
        mapper = self.actor.GetMapper()
        bounds = mapper.GetInput().GetBounds() if mapper.GetInput() is not None else None
        if not bounds or bounds[0] > bounds[1] or bounds[2] > bounds[3] or bounds[4] > bounds[5]:
            self.remove_plane(mapper)
            self.position_label.setText("--")
            self.render()
            return
        axis = self.active_axis if self.active_axis is not None else 0
        coordinate = bounds[2 * axis] + (bounds[2 * axis + 1] - bounds[2 * axis]) * self.slider.value() / 1000
        self.position_label.setText(f"{coordinate:.4g}")
        if active:
            origin = [(bounds[2 * i] + bounds[2 * i + 1]) / 2 for i in range(3)]
            origin[axis] = coordinate
            normal = [0.0, 0.0, 0.0]
            normal[axis] = -1.0 if self.reversed else 1.0
            transform = vtk.vtkTransform()
            transform.SetMatrix(self.actor.GetMatrix())
            self.plane.SetOrigin(transform.TransformPoint(origin))
            self.plane.SetNormal(transform.TransformNormal(normal))
            planes = mapper.GetClippingPlanes()
            if planes is None or not planes.IsItemPresent(self.plane):
                mapper.AddClippingPlane(self.plane)
        else:
            self.remove_plane(mapper)
        self.render()

    def remove_plane(self, mapper):
        planes = mapper.GetClippingPlanes()
        if planes is not None and planes.IsItemPresent(self.plane):
            mapper.RemoveClippingPlane(self.plane)
