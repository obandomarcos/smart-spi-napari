#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   _acquisition_widget.py
@Time    :   2024/11/05 15:21:52
@Author  :   Marcos Obando 
@Version :   1.0
@Contact :   marcos.obando@cwi.nl
@License :   None
@Desc    :   None
'''


# %%
import os, sys

file_dir = "/".join(os.path.abspath(__file__).split("/")[:-3])
sys.path.append(file_dir)

from processors.AcquisitionProcessor import AcquisitionProcessor
from widget.widget_settings import Settings, Combo_box
import gc
import torch

# import processors
import napari
from qtpy.QtWidgets import (
    QVBoxLayout,
    QSplitter,
    QHBoxLayout,
    QWidget,
    QPushButton,
    QLineEdit,
    QSpinBox,
    QDoubleSpinBox,
    QFormLayout,
    QComboBox,
    QLabel,
    QProgressBar,
)
from qtpy.QtCore import Qt, QThread, Signal
from napari.layers import Image
import numpy as np
from napari.qt.threading import thread_worker
from magicgui.widgets import FunctionGui
from magicgui import magic_factory, magicgui
import warnings
from time import time
import scipy.ndimage as ndi
from enum import Enum
import cv2
import tqdm
import numpy as np


def min_max_normalize(image):
    return (image - image.min()) / (image.max() - image.min()) * 255


# this thread is used to update the progress bar
class BarThread(QThread):
    progressChanged = Signal(int)

    def __init__(self, parent=None):
        super(BarThread, self).__init__(parent)
        self.max = 1
        self.min = 0
        self.value = 1

    def run(self):
        percent = (self.value - self.min) / (self.max - self.min) * 100
        self.progressChanged.emit(int(percent))


class AcquisitionWidget(QWidget):

    name = "Acquisition"

    def __init__(self, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()
        self.setup_ui()

    def setup_ui(self):

        # initialize layout
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        def add_section(_layout, _title):
            splitter = QSplitter(Qt.Vertical)
            _layout.addWidget(splitter)
            # _layout.addWidget(QLabel(_title))

        settings_layout = QVBoxLayout()
        add_section(settings_layout, "Settings")
        self.layout.addLayout(settings_layout)
        self.createSettings(settings_layout)

    def createSettings(self, slayout):
        
        self.start_acquisition_processor()

        self.pattern_size = Settings(
            "Pattern Size", dtype=int, initial=32, layout=slayout, write_function=self.set_acquisition_processor
        )
        self.sample_rate = Settings(
            "Sample Rate", dtype=int, initial=2000, layout=slayout, write_function=self.set_acquisition_processor
        )
        self.samples = Settings(
            "# of samples", dtype=int, initial=10000, layout=slayout, write_function=self.set_acquisition_processor
        )
        self.number_of_patterns = Settings(
            "# of patterns", dtype=int, initial=255, layout=slayout, write_function=self.set_acquisition_processor
        )
        self.drop_samples = Settings(
            "Drop samples chopper", dtype=int, initial=1, layout=slayout, write_function=self.set_acquisition_processor
        ) 

        calculate_btn = QPushButton("Acquire")
        calculate_btn.clicked.connect(self.acquire)
        slayout.addWidget(calculate_btn)


    def set_acquisition_processor(self, *args):
        """
        Set acquisition arguments
        """

        if hasattr(self, "h"):

            self.h.pattern_size = self.pattern_size.val
            self.h.sample_rate = self.sample_rate.val
            self.h.samples = self.samples.val
            self.h.number_of_patterns = self.number_of_patterns.val
            self.h.drop_samples = self.drop_samples.val
            self.h.set_acquisition_process()

    def start_acquisition_processor(self):
        self.isCalibrated = False

        if hasattr(self, "h"):
            self.stop_acquisition_processor()
            self.start_acquisition_processor()
        else:
            print("Reset")
            self.h = AcquisitionProcessor()

    def stop_acquisition_processor(self):
        if hasattr(self, "h"):
            delattr(self, "h")

    def reset_processor(self, *args):

        self.isCalibrated = False
        self.stop_acquisition_processor()
        self.start_acquisition_processor()

    def add_magic_function(self, widget, _layout):

        self.viewer.layers.events.inserted.connect(widget.reset_choices)
        self.viewer.layers.events.removed.connect(widget.reset_choices)
        _layout.addWidget(widget.native)

    def show_image(self, image_values, fullname, **kwargs):

        if "scale" in kwargs.keys():
            scale = kwargs["scale"]
        else:
            scale = [1.0] * 2

        if "hold" in kwargs.keys() and fullname in self.viewer.layers:

            self.viewer.layers[fullname].data = image_values
            self.viewer.layers[fullname].scale = scale

        else:
            layer = self.viewer.add_image(image_values, name=fullname, scale=scale, interpolation2d="linear", cache=False)
            return layer
        
    #% Functions
    def acquire(self):
        
        def update_acquisition_image(stack):

            imname = "stack"
            self.show_image(stack, fullname=imname)
            print("Stack reconstruction completed")
            gc.collect()
            torch.cuda.empty_cache()

        @thread_worker(
            connect={"returned": update_acquisition_image},
        )
        def _acquisition():
            
            acquired_raw = self.h.acquire()
            print(acquired_raw)
            chopped_meas = self.h.chopper(acquired_raw[0], acquired_raw[1], self.drop_samples.val)
            
            return chopped_meas
        
        _acquisition()


@magic_factory
def choose_layer(image: Image):
    pass  # TODO: substitute with a qtwidget without magic functions