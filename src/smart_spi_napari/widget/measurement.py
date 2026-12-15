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
import numpy as np
import scipy.io
from magicgui.types import FileDialogMode
from magicgui.widgets import FileEdit
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QFileDialog, QPushButton, QVBoxLayout, QWidget

from ..processors.user_data import (
    ground_truth_source,
    load_measurement,
    load_pattern_matrix,
    measurement_image,
)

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

        # -- own data --------------------------------------------------------
        own = SectionBox("Your own data", viewer=viewer)
        self.load_measurement_button = QPushButton("Load measurement...")
        self.load_measurement_button.clicked.connect(
            lambda: self._ask_and_load(
                "Load measurement", self.load_measurement_file
            )
        )
        own.addWidget(self.load_measurement_button)
        self.load_matrix_button = QPushButton("Load pattern matrix...")
        self.load_matrix_button.clicked.connect(
            lambda: self._ask_and_load(
                "Load pattern matrix", self.load_pattern_matrix_file
            )
        )
        own.addWidget(self.load_matrix_button)
        self.load_truth_button = QPushButton("Load ground truth...")
        self.load_truth_button.clicked.connect(
            lambda: self._ask_and_load(
                "Load ground truth image", self.load_ground_truth_file,
                images=True,
            )
        )
        own.addWidget(self.load_truth_button)
        self.own_data_status = HintLabel(
            "Measurement: one value per pattern (.mat/.npy/.npz/.csv/.txt). "
            "Pattern matrix: one flattened pattern per row, as many rows as "
            "measured values (fewer than pixels is fine for a subsampled set); "
            "only needed if the patterns are not a set built in the Patterns "
            "tab. Ground truth: "
            "a reference image"
            + (", which the simulator then measures." if self.h.simulate else ".")
            ,
            viewer=viewer,
        )
        own.addWidget(self.own_data_status)
        layout.addWidget(own)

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

    # -- own data ------------------------------------------------------------

    _DATA_FILTER = "Data (*.mat *.npy *.npz *.csv *.txt);;All files (*)"
    _IMAGE_FILTER = (
        "Images and data (*.png *.tif *.tiff *.jpg *.jpeg *.bmp "
        "*.mat *.npy *.npz *.csv *.txt);;All files (*)"
    )

    def _ask_and_load(self, title, loader, images=False):
        path, _ = QFileDialog.getOpenFileName(
            self, title, str(self.folder_chooser.value),
            self._IMAGE_FILTER if images else self._DATA_FILTER,
        )
        if not path:
            return None
        try:
            return loader(path)
        except Exception as exc:  # a bad file must not take napari down
            self._report(exc)
            return None

    def load_measurement_file(self, path, key=None):
        """
        Add a measurement recorded elsewhere as a layer, selected so that
        Reconstruct acts on it. Its values must be in pattern order, matching
        the rows of the pattern set in use.
        """
        y = load_measurement(path, key=key)
        name = Path(path).stem
        layer = self.show_image(measurement_image(y), fullname=name)
        self.viewer.layers.selection.active = layer

        rows = np.shape(self.h.p.Mmatrix)[0] if self.h.p is not None else None
        note = f"Loaded measurement '{name}': {y.size} values."
        if rows is not None and rows != y.size:
            note += (
                f" The current pattern set has {rows} patterns: build the "
                "matching set or load its pattern matrix before reconstructing."
            )
        self.own_data_status.setText(note)
        print(note)
        self.refresh_plot()
        return layer

    def load_pattern_matrix_file(self, path, key=None):
        """Reconstruct with a pattern matrix from a file (patterns as rows)."""
        matrix = load_pattern_matrix(path, key=key)
        self.h.use_pattern_matrix(matrix)
        side = self.h.pattern_size
        note = (
            f"Using pattern matrix '{Path(path).name}': {matrix.shape[0]} "
            f"patterns of {side}x{side} pixels"
            + (
                f" (subsampled, s/N = {matrix.shape[0]}/{side**2} = "
                f"{matrix.shape[0] / side**2:.3f}; use ridge, TV, DPIR, DPS or DDS)."
                if matrix.shape[0] < side * side else "."
            )
        )
        self.own_data_status.setText(note)
        print(note)
        return matrix

    def load_ground_truth_file(self, path, key=None):
        """
        Add a reference image at the current reconstruction size. In
        simulation it also becomes the object the detector measures.
        """
        from ..hardware import load_phantom

        n = int(self.h.pattern_size)
        source = ground_truth_source(path, key=key)
        image = load_phantom(source, n)
        selected = self.viewer.layers.selection.active
        layer = self.show_image(
            image, fullname=f"ground truth ({Path(path).stem})", hold=True
        )
        if selected is not None:
            self.viewer.layers.selection.active = selected

        note = f"Ground truth '{Path(path).name}' shown at {n}x{n}"
        if self.h.use_ground_truth(source):
            note += "; the simulator now measures it."
        else:
            note += "."
        self.own_data_status.setText(note)
        print(note)
        return layer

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
