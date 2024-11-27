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
from pathlib import Path
from napari_plugin_engine import napari_hook_implementation
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QMenu,
    QWidget,
    QVBoxLayout,
    QLabel,
    QFileDialog,
    QTabWidget,
    QLineEdit,
    QListView,
    QTreeView,
    QListWidget
)
from qtpy.QtCore import  (
    QDir,
    QModelIndex,
    QPoint,
    QRegExp,
    QSortFilterProxyModel,
    Qt,
)
from qtpy.QtGui import QFileSystemModel
from napari.viewer import Viewer
from magicgui.widgets import FileEdit
from magicgui.types import FileDialogMode

from typing import Any, Dict, Optional, Tuple

import matplotlib.ticker as mticker
import napari
import numpy as np
import numpy.typing as npt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QWidget

from .base import SingleAxesWidget
from .util import Interval

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qtpy.QtCore import QModelIndex

from napari_tools_menu import register_dock_widget
import nidaqmx
from nidaqmx.system import System

import napari_matplotlib as nmplot
import scipy 

from scipy.linalg import hadamard

def min_max_normalize(image):
    return (image - image.min()) / (image.max() - image.min()) * 255

from typing import Any, Dict, Optional, Tuple

import matplotlib.ticker as mticker
import napari
import numpy as np
import numpy.typing as npt
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QWidget

from .base import SingleAxesWidget
from .util import Interval

__all__ = ["SliceWidget"]


class Order_modes(Enum):
    N_4 = 2
    N_8 = 3
    N_16 = 4
    N_32 = 5
    N_64 = 6
    N_128 = 7
    N_256 = 8

class Pattern_modes(Enum):
    Hadamard = 0
    ScrambledHadamard = 1
    Random = 2

__all__ = ["SliceWidget"]

_dims_sel = ["x", "y"]
_dims = ["x", "y", "z"]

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
        # Make sure all ticks lie on integer values

class MainWidget(QTabWidget):
    """
    Creates main widget for smart-2pm plugin
    """
    name = "Main Widget"
    def __init__(self, viewer: napari.Viewer):

        self.viewer = viewer
        super().__init__()

        def add_section(_layout, _title):
            splitter = QSplitter(Qt.Vertical)
            _layout.addWidget(splitter)
            _layout.addWidget(QLabel(_title))

        self.acquisition_params_widget = QWidget()
        self.addTab(self.acquisition_params_widget, "Acq. parameters")
        self.start_acquisition_processor()

        self.params_layout = QVBoxLayout()
        self.daq_widget = DAQWidget(self.h, self.viewer)
        self.params_layout.addWidget(QLabel("DAQ"))
        self.params_layout.addWidget(self.daq_widget)
        
        add_section(self.params_layout, "DMD")
        self.dmd_widget = DMDWidget(self.h, self.viewer)
        self.params_layout.addWidget(self.dmd_widget)
        self.acquisition_params_widget.setLayout(self.params_layout)
        
        self.measurement_widget = QWidget()
        self.measurement_widget_layout = QVBoxLayout()
        self.addTab(self.measurement_widget, "Measure")

        self.set_measurement_button = QPushButton("Measure with parameters")
        self.measurement_widget_layout.addWidget(self.set_measurement_button)
        self.set_measurement_button.clicked.connect(self.measure)
        
        current_directory: Path = Path(os.getcwd())
        self.folder_chooser = FileEdit(
            mode="rm",
            value=current_directory,
        )
        
        self.measurement_widget_layout.addWidget(self.folder_chooser.native)
        self.save_measurement_button = QPushButton("Save measurement")
        self.measurement_widget_layout.addWidget(self.save_measurement_button)
        self.save_measurement_button.clicked.connect(self.save_measurement)

        self.reconstruct_image_button = QPushButton("Reconstruct image")
        self.measurement_widget_layout.addWidget(self.reconstruct_image_button)
        self.reconstruct_image_button.clicked.connect(self.reconstruct)

        self.slicer = SliceWidget(self.viewer, self.measurement_widget)
        self.measurement_widget_layout.addWidget(self.slicer)
        self.measurement_widget.setLayout(self.measurement_widget_layout)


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

    @property
    def _layer(self) -> napari.layers.Layer:
        """
        Layer being plotted.
        """
        return self.viewer.layers[0]
    
    def save_measurement(self):

        scipy.io.savemat(os.path.join(str(self.folder_chooser.value[0]), self._layer.name), {"a": self._layer.data.flatten(), "label":self._layer.name})

    def reconstruct(self):

        def update_acquisition_image(stack):

            imname = "stack"
            self.show_image(stack, fullname=imname) 
            print("Stack reconstruction completed")
            self.slicer.draw()
            gc.collect()
            torch.cuda.empty_cache()

        @thread_worker(
            connect={"returned": update_acquisition_image},
        )
        def _rec():
            
            return self.h.reconstruct(self._layer.data.flatten())

        _rec()

    def measure(self):
        
        def update_acquisition_image(stack):

            imname = "stack"
            self.show_image(stack, fullname=imname)
            print("Stack reconstruction completed")
            self.slicer.draw()
            gc.collect()
            torch.cuda.empty_cache()

        
        @thread_worker(
            connect={"returned": update_acquisition_image},
        )
        def _acquisition():
            
            data = self.h.acquire()
            chopped_data = self.h.chopper(data[1,:], data[0,:], 2)

            return chopped_data
         
        _acquisition()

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
    

        
class DMDWidget(QTabWidget):
    name = "DMD"
    def __init__(self, acquisition, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        self.params_widget = QWidget()
        
        self.addTab(self.params_widget, "Params")
        self.params_widget_layout = QVBoxLayout()

        self.initialize_dmd_button = QPushButton("Initialize DMD")
        self.params_widget_layout.addWidget(self.initialize_dmd_button)
        self.initialize_dmd_button.clicked.connect(self.initialize_dmd)
    

        self.shape_in_dmd = Settings(
            "DMD Square pattern shape [pixels]", dtype=int, initial=350, layout=self.params_widget_layout, write_function=self.set_dmd_pattern_settings
        )
        self.rotate_stack = Settings(
            "Rotate stack [deg]", dtype=float, initial=0, layout=self.params_widget_layout, write_function=self.set_dmd_pattern_settings
        )
        self.xcenter = Settings(
            "X center [pixels]", dtype=int, initial=512, layout=self.params_widget_layout, write_function=self.set_dmd_pattern_settings
        )
        self.ycenter = Settings(
            "Y center [pixels]", dtype=int, initial=384, layout=self.params_widget_layout, write_function=self.set_dmd_pattern_settings
        )
        self.timing = Settings(
            "Projection time [ms]", dtype=float, initial=1, layout=self.params_widget_layout, write_function=self.set_dmd_pattern_settings
        )
        # Add invert pattern in sequence
        self.invert_patterns_button = Settings(
            "Invert patterns", dtype=bool, initial=False, layout=self.params_widget_layout, write_function=self.invert_patterns
        )

        self.set_parameters_button = QPushButton("Set parameters")
        self.params_widget_layout.addWidget(self.set_parameters_button)
        self.set_parameters_button.clicked.connect(self.set_parameters)
        self.params_widget.setLayout(self.params_widget_layout)

        self.close_dmd_button = QPushButton("Close DMD")
        self.params_widget_layout.addWidget(self.close_dmd_button)
        self.close_dmd_button.clicked.connect(self.close_dmd)

        self.patterns_widget = QWidget()
        self.addTab(self.patterns_widget, "Patterns")
        
        self.patterns_widget_layout = QVBoxLayout()
        self.pattern_order = Combo_box(
            "Pattern Order", choices=Order_modes, layout=self.patterns_widget_layout, write_function=self.load_sequence_from_build
        )
        self.pattern_type = Combo_box(
            "Pattern type", choices=Pattern_modes, layout=self.patterns_widget_layout, write_function=self.load_sequence_from_build
        )
        
        self.select_patterns_button = QPushButton("Build and load patterns")
        self.patterns_widget_layout.addWidget(self.select_patterns_button)
        self.select_patterns_button.clicked.connect(self.set_patterns_build)
        
        self.init_pattern_selection_widget(self.patterns_widget_layout)
        self.patterns_widget.setLayout(self.patterns_widget_layout)
    
    def invert_patterns(self):

        self.h.invert = self.invert_patterns_button.val
        self.h.set_sequence()

    def initialize_dmd(self):

        self.h.init_dmd()

    def close_dmd(self):

        self.h.close_dmd()

    def set_patterns_build(self):

        if self.pattern_type.val == Pattern_modes.Hadamard.value:
            self.patterns_type_str = "Hadamard - order "+str(self.pattern_order.val+2)
            self.sequence_type = "hadamard"
            self.h.pattern_size =  2**(self.pattern_order.val+2)
        elif self.pattern_type.val == Pattern_modes.ScrambledHadamard.value:
            self.patterns_type_str = "Scrambled Hadamard - order "+str(self.pattern_order.val+2)
            self.sequence_type = "scrambled"
            self.h.pattern_size = 2**(self.pattern_order.val+2)+2
        elif self.pattern_type.val == Pattern_modes.Random.value:
            self.patterns_type_str = "Random - order"+str(self.pattern_order.val+2)
            self.h.pattern_size =  2**(self.pattern_order.val+2)
            self.sequence_type = "random"
        else:
            self.patterns_type_str = "Unknown"
        
        self.list_widget.addItem(self.patterns_type_str)
        self.list_widget.show()
        
        self.h.sequence_type = self.sequence_type
        self.h.build_sequence()
        self.h.load_current_sequence()
    
    def set_parameters(self):
        
        self.h.sequence_time = self.timing.val
        self.h.dmd1.setTiming(self.h.sequence_time)
        self.h.rotation_pattern = self.rotate_stack.val
        self.h.pattern_size_dmd = self.shape_in_dmd.val
        self.h.pattern_order = self.pattern_order.val
        self.h.number_of_patterns = 2**(self.pattern_order.val+2)*2**(self.pattern_order.val+2)
        

    def init_pattern_selection_widget(self, widget_layout):
        # --------------------------------------------
        # Directory selection
        current_directory: Path = Path(os.getcwd())

        self.folder_chooser = FileEdit(
            mode=FileDialogMode.EXISTING_DIRECTORY,
            value=current_directory,
        )
        
        widget_layout.addWidget(self.folder_chooser.native)


        self.select_patterns_button = QPushButton("Load sequence from folder...")
        widget_layout.addWidget(self.select_patterns_button)
        
        # Tree view and image selection
        self.list_widget = QListWidget()
        widget_layout.addWidget(self.list_widget)

        self.clear_patterns_button = QPushButton("Clear sequences")
        widget_layout.addWidget(self.clear_patterns_button)
        self.list_widget.show()

        self.select_patterns_button.clicked.connect(self.load_sequence_from_folder)
        self.clear_patterns_button.clicked.connect(self.clear_sequences)
    
    def load_sequence_from_build(self):
        
        ## Assertion
        patterns_type = self.pattern_type.val

        if patterns_type == Pattern_modes.Hadamard.value:
            self.patterns_type_str = "Hadamard - order "+str(self.pattern_order.val+2)
            self.sequence_type = "hadamard"
        elif patterns_type == Pattern_modes.ScrambledHadamard.value:
            self.patterns_type_str = "Scrambled Hadamard - order "+str(self.pattern_order.val+2)
            self.sequence_type = "scrambled"
        elif patterns_type == Pattern_modes.Random.value:
            self.patterns_type_str = "Random - order"+str(self.pattern_order.val+2)
            self.sequence_type = "random"
        else:
            self.patterns_type_str = "Unknown"
        

    def load_sequence_from_folder(self):
        
        ## Assertion
        patterns_folder = str(self.folder_chooser.value)
        
        self.h.pattern_folder =  patterns_folder
        self.h.build_sequence(load_from_folder = True)
        self.h.load_current_sequence()
        self.h.set_sequence()

        ## Load to list
        self.list_widget.addItem(patterns_folder)
        self.list_widget.show()
    
    def clear_sequences(self):

        self.h.release_sequence()
        self.list_widget.clear()


class DAQWidget(QWidget):
    name = "DAQ"
    def __init__(self, acquisition, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        
        self.params_widget_layout = QVBoxLayout()
        self.sample_rate = Settings(
            "Sample rate [Hz]", dtype=np.int64, initial=1000, vmax = 2**17-1, layout=self.params_widget_layout, write_function=self.set_daq_parameters
        )
        self.samples = Settings(
            "# of samples", dtype=int, initial=1000, layout=self.params_widget_layout, write_function=self.set_daq_parameters
        )
        
        self.trigger_channel = Combo_box(
            "Trigger channel", choices=self.enumerate_devices(), layout=self.params_widget_layout, write_function=self.set_daq_parameters
        )
        self.signal_channel = Combo_box(
            "Signal channel", choices=self.enumerate_devices(), layout=self.params_widget_layout, write_function=self.set_daq_parameters
        )

        self.select_parameters_daq_button = QPushButton("Set DAQ parameters")
        self.params_widget_layout.addWidget(self.select_parameters_daq_button)
        self.select_parameters_daq_button.clicked.connect(self.set_daq_parameters)

        self.setLayout(self.params_widget_layout)

    def set_daq_parameters(self):
        """
        Set DAQ parameters
        """

        self.h.sample_rate = self.sample_rate.val
        self.h.samples = self.samples.val
        self.h.trigger_channel = self.channels[self.trigger_channel.val]
        self.h.signal_channel = self.channels[self.signal_channel.val]

    def enumerate_devices(self):
        """
        Enumerates channels from available NI-DAQ devices
        """
        try:
            local_system = nidaqmx.system.System.local()
            devices = []
            self.channels = []
            for device in local_system.devices:
                devices.append(device.name)
                for channel in device.ai_physical_chans:
                    self.channels.append(channel.name)
            return self.channels
        
        except:
            return []