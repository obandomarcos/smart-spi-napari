#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   main.py
@Author  :   Marcos Obando
@Desc    :   The dockable widget: one tab per stage of the experiment.

    Acquisition  -> devices and detector sampling   (acquisition.py)
    Patterns     -> what gets projected             (pattern.py)
    Measure      -> run it, inspect it, save it     (measurement.py)
    Reconstruct  -> recover the image               (reconstruction.py)

Each panel is an independent QWidget that talks to the shared
AcquisitionProcessor, so they can be used on their own or rearranged.
'''

import napari
from qtpy.QtWidgets import QMessageBox, QScrollArea, QTabWidget

from ..hardware import resolve_simulate
from ..processors.AcquisitionProcessor import AcquisitionProcessor
from .acquisition import AcquisitionWidget
from .measurement import MeasurementWidget
from .pattern import PatternWidget
from .reconstruction import ReconstructionWidget
from .style import apply_style

__all__ = ["MainWidget"]


class MainWidget(QTabWidget):
    """
    Creates main widget for the smart-spi plugin.

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer the widget is docked into.
    simulate : bool or None
        True runs against simulated DMD/DAQ backends, False against the real
        hardware, None auto-detects (see ``smart_spi_napari.hardware``).
    noise : float
        Noise std-dev of the simulated detector signal; ignored on hardware.
    phantom : str, path, ndarray or None
        Object the simulation images; ignored on hardware. See
        ``smart_spi_napari.hardware.available_phantoms``.
    """

    name = "Main Widget"

    def __init__(
        self,
        viewer: napari.Viewer,
        simulate=None,
        noise=0.0,
        phantom=None,
    ):
        self.viewer = viewer
        self.simulate = resolve_simulate(simulate)
        self.noise = noise
        self.phantom = phantom
        super().__init__()

        self.start_acquisition_processor()

        self.acquisition_widget = AcquisitionWidget(
            self.h, self.viewer, report=self._report
        )
        self.pattern_widget = PatternWidget(
            self.h, self.viewer, report=self._report
        )
        self.measurement_widget = MeasurementWidget(
            self.h, self.viewer, report=self._report
        )
        self.reconstruction_widget = ReconstructionWidget(
            self.h,
            self.viewer,
            report=self._report,
            source=self.measurement_widget,
        )

        for panel, title in (
            (self.acquisition_widget, "Acquisition"),
            (self.pattern_widget, "Patterns"),
            (self.measurement_widget, "Measure"),
            (self.reconstruction_widget, "Reconstruct"),
        ):
            self.addTab(self._scrollable(panel), title)

        apply_style(self, self.viewer)

    # -- infrastructure ----------------------------------------------------

    @staticmethod
    def _scrollable(content):
        """
        Put a panel in a scroll area.

        Without this the tab's minimum size is the sum of everything in it, and
        napari's dock cannot shrink below that, so on a normally sized window
        the image canvas is squeezed to nothing.
        """
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(content)
        area.setFrameShape(QScrollArea.NoFrame)
        return area

    def _report(self, exc):
        """Show a failure instead of losing it in a worker thread."""
        print(f"smart-spi: {type(exc).__name__}: {exc}")
        QMessageBox.warning(self, "SMART-SPI", f"{type(exc).__name__}: {exc}")

    def start_acquisition_processor(self):
        self.isCalibrated = False

        if hasattr(self, "h"):
            self.stop_acquisition_processor()
        print("Reset")
        self.h = AcquisitionProcessor(
            simulate=self.simulate, noise=self.noise, phantom=self.phantom
        )

    def stop_acquisition_processor(self):
        if hasattr(self, "h"):
            delattr(self, "h")

    # -- convenience for scripts and tests ---------------------------------

    @property
    def slicer(self):
        """The 1D plot, owned by the measurement panel."""
        return self.measurement_widget.slicer

    @property
    def _layer(self) -> napari.layers.Layer:
        """Layer the measurement panel is acting on."""
        return self.measurement_widget._layer

    def show_image(self, image_values, fullname, **kwargs):
        return self.measurement_widget.show_image(
            image_values, fullname, **kwargs
        )

    def measure(self):
        return self.measurement_widget.measure()

    def reconstruct(self):
        return self.reconstruction_widget.reconstruct()

    def show_target(self):
        return self.measurement_widget.show_target()

    def save_measurement(self):
        return self.measurement_widget.save_measurement()
