#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   plot.py
@Author  :   Marcos Obando
@Desc    :   1D plot of the selected layer, used by the measurement panel.
'''

from typing import Any, Optional, Tuple

import napari
import numpy as np
import numpy.typing as npt
from qtpy.QtCore import QThread, Signal
from qtpy.QtWidgets import QHBoxLayout, QWidget

from .base import SingleAxesWidget
from .util import Interval

__all__ = ["SliceWidget", "BarThread"]


class BarThread(QThread):
    """Emits a percentage, used to drive a progress bar."""

    progressChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.max = 1
        self.min = 0
        self.value = 1

    def run(self):
        percent = (self.value - self.min) / (self.max - self.min) * 100
        self.progressChanged.emit(int(percent))


class SliceWidget(SingleAxesWidget):
    """
    Plot a 1D slice along a given dimension.
    """

    n_layers_input = Interval(1, 1)
    input_layer_types = (napari.layers.Image,)

    def __init__(
        self,
        napari_viewer: napari.viewer.Viewer,
        parent: Optional[QWidget] = None,
    ):
        # Setup figure/axes
        super().__init__(napari_viewer, parent=parent)

        button_layout = QHBoxLayout()
        self.layout().addLayout(button_layout)

        # A matplotlib canvas asks for 640x480 by default, which alone is wider
        # than a sensible dock; ask for something small and let it grow.
        self.figure.set_size_inches(3.0, 2.0)
        self.canvas.setMinimumSize(120, 100)

    @property
    def _layer(self) -> napari.layers.Layer:
        """
        Layer being plotted.
        """
        return self.layers[0]

    def _get_xy(self) -> Tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """
        Get data for plotting.
        """
        y = self._layer.data.flatten()

        return np.arange(np.prod(y.shape)), y

    def draw(self) -> None:
        """
        Clear axes and draw a 1D plot.
        """
        x, y = self._get_xy()

        self.axes.plot(x, y)
        self.axes.set_title(self._layer.name)
