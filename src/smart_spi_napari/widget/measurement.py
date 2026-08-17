#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   measurement.py
@Author  :   Marcos Obando
@Desc    :   Run an acquisition, inspect the raw measurement, save it.
'''

import os
from pathlib import Path

import napari
import scipy.io
from magicgui.types import FileDialogMode
from magicgui.widgets import FileEdit
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget

from .plot import SliceWidget
from .style import HintLabel, SectionBox, plugin_font

__all__ = ["MeasurementWidget"]


class MeasurementWidget(QWidget):
    """
    Project the loaded sequence, chop the detector trace, show and save it.

    Parameters
    ----------
    acquisition : AcquisitionProcessor
    viewer : napari.Viewer
    report : callable or None
        Called with an exception when a background task fails.
    """

    name = "Measure"

    TARGET_LAYER_NAME = "target (simulated)"

    def __init__(self, acquisition, viewer: napari.Viewer, report=None):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        self._report = report or (lambda exc: print(f"smart-spi: {exc}"))

        layout = QVBoxLayout()
        layout.setSpacing(8)

        # -- acquire ---------------------------------------------------------
        acquire = SectionBox("Acquire", viewer=viewer)
        self.set_measurement_button = QPushButton("Measure with parameters")
        self.set_measurement_button.setProperty("smartspi", "primary")
        self.set_measurement_button.setFont(plugin_font("body", viewer))
        self.set_measurement_button.clicked.connect(self.measure)
        acquire.addWidget(self.set_measurement_button)
        acquire.addWidget(
            HintLabel(
                "Projects the loaded sequence and adds the chopped "
                "measurement as a layer.",
                viewer=viewer,
            )
        )

        if self.h.simulate:
            self.show_target_button = QPushButton("Show simulated target")
            self.show_target_button.clicked.connect(self.show_target)
            acquire.addWidget(self.show_target_button)
        layout.addWidget(acquire)

        # -- save ------------------------------------------------------------
        save = SectionBox("Save", viewer=viewer)
        current_directory: Path = Path(os.getcwd())
        self.folder_chooser = FileEdit(
            mode=FileDialogMode.EXISTING_DIRECTORY,
            value=current_directory,
        )
        save.addWidget(self.folder_chooser.native)

        self.save_measurement_button = QPushButton("Save measurement")
        self.save_measurement_button.clicked.connect(self.save_measurement)
        save.addWidget(self.save_measurement_button)
        save.addWidget(
            HintLabel(
                "Writes the selected layer to a MATLAB .mat file.",
                viewer=viewer,
            )
        )
        layout.addWidget(save)

        # -- trace -----------------------------------------------------------
        trace = SectionBox("Selected layer", viewer=viewer)
        self.slicer = SliceWidget(self.viewer, self)
        trace.addWidget(self.slicer)
        layout.addWidget(trace, stretch=1)

        self.setLayout(layout)

    # -- layers ------------------------------------------------------------

    @property
    def _layer(self) -> napari.layers.Layer:
        """
        Layer being operated on: the selected one, else the first. Selecting
        explicitly matters once the viewer holds more than the measurement --
        a reconstruction, or the simulated target.
        """
        active = self.viewer.layers.selection.active
        if active is not None:
            return active
        return self.viewer.layers[0]

    def show_image(self, image_values, fullname, **kwargs):
        scale = kwargs.get("scale", [1.0] * 2)

        if "hold" in kwargs and fullname in self.viewer.layers:
            self.viewer.layers[fullname].data = image_values
            self.viewer.layers[fullname].scale = scale
            return self.viewer.layers[fullname]

        return self.viewer.add_image(
            image_values,
            name=fullname,
            scale=scale,
            interpolation2d="linear",
            cache=False,
        )

    def refresh_plot(self):
        """Redraw the 1D trace for the currently selected layer."""
        self.slicer._draw()

    # -- actions -----------------------------------------------------------

    def measure(self):
        def update_acquisition_image(stack):
            self.show_image(stack, fullname="stack", hold=True)
            print("Measurement completed")
            self.refresh_plot()

        @thread_worker(
            connect={
                "returned": update_acquisition_image,
                "errored": self._report,
            },
        )
        def _acquisition():
            data = self.h.acquire()
            return self.h.chopper(
                data[1, :], data[0, :], self.h.drop_samples
            )

        _acquisition()

    def show_target(self):
        """
        Add the ground truth the simulator is measuring, for side-by-side
        comparison with a reconstruction.
        """
        target = self.h.simulated_target()
        if target is None:
            self._report(RuntimeError("No simulated target on real hardware."))
            return

        selected = self.viewer.layers.selection.active
        self.show_image(target, fullname=self.TARGET_LAYER_NAME, hold=True)
        # Leave the user's selection alone, so pressing Reconstruct next still
        # acts on their measurement rather than on the target.
        if selected is not None:
            self.viewer.layers.selection.active = selected
        print(f"Simulated target shown at {target.shape[0]}x{target.shape[1]}")

    def save_measurement(self):
        if len(self.viewer.layers) == 0:
            self._report(RuntimeError("There is no layer to save yet."))
            return

        folder = Path(str(self.folder_chooser.value))
        target = folder / f"{self._layer.name}.mat"
        scipy.io.savemat(
            str(target),
            {"a": self._layer.data.flatten(), "label": self._layer.name},
        )
        print(f"Measurement saved to {target}")
