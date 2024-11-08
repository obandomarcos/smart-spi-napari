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
    QLineEdit,
    QTreeView,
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

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qtpy.QtCore import QModelIndex

from napari_tools_menu import register_dock_widget



def min_max_normalize(image):
    return (image - image.min()) / (image.max() - image.min()) * 255

class Order_modes(Enum):
    N_4 = 4
    N_8 = 8
    N_16 = 16
    N_32 = 32
    N_64 = 64
    N_128 = 128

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

class DirectoryFriendlyFilterProxyModel(QSortFilterProxyModel):
    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        """Accepts directories and files that pass the base class's filter
        
        Note: This custom proxy ensures that we can search for filenames and keep the directories
        in the tree view
        """
        # Get the index for the row
        model = self.sourceModel()
        index = model.index(source_row, 0, source_parent)

        # Always accept directories
        if model.isDir(index):
            return True

        # For files, use the base class's implementation
        return super().filterAcceptsRow(source_row, source_parent)


@register_dock_widget(menu="Utilities > Folder browser")
class FolderBrowser(QWidget):
    """Main Widget for the Folder Browser Dock Widget
    
    The napari viewer is passed in as an argument to the constructor
    """
    viewer: Viewer
    folder_chooser: FileEdit
    file_system_model: QFileSystemModel
    proxy_model: DirectoryFriendlyFilterProxyModel
    search_field: QLineEdit
    tree_view: QTreeView

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer

        self.setLayout(QVBoxLayout())

        # --------------------------------------------
        # Directory selection
        current_directory: Path = Path(QFileDialog.getExistingDirectory(self, "Select Directory"))
        self.layout().addWidget(QLabel("Directory"))
        self.folder_chooser = FileEdit(
            mode=FileDialogMode.EXISTING_DIRECTORY,
            value=current_directory,
        )
        self.layout().addWidget(self.folder_chooser.native)

        def directory_changed(*_) -> None:
            current_directory = Path(self.folder_chooser.value)
            self.tree_view.setRootIndex(
                self.proxy_model.mapFromSource(
                    self.file_system_model.index(current_directory.as_posix())
                )
            )

        self.folder_chooser.line_edit.changed.connect(directory_changed)

        # --------------------------------------------
        # File system abstraction with proxy for search filtering
        self.file_system_model = QFileSystemModel()
        self.file_system_model.setRootPath(QDir.rootPath())
        self.proxy_model = DirectoryFriendlyFilterProxyModel()
        self.proxy_model.setSourceModel(self.file_system_model)

        # Create search box and connect to proxy model
        self.layout().addWidget(QLabel("File filter"))
        self.search_field = QLineEdit()
        # Note: We should agree on the best regex interaction to provide here
        def update_filter(text: str) -> None:
            self.proxy_model.setFilterRegExp(QRegExp(text, Qt.CaseInsensitive))
        self.search_field.textChanged.connect(update_filter)
        search_widget = QWidget()
        search_widget.setLayout(QHBoxLayout())
        search_widget.layout().addWidget(QLabel("Search:"))
        search_widget.layout().addWidget(self.search_field)
        self.layout().addWidget(search_widget)

        # Tree view and image selection
        self.tree_view = QTreeView()
        self.tree_view.setModel(self.proxy_model)
        self.tree_view.setRootIndex(
            self.proxy_model.mapFromSource(
                self.file_system_model.index(current_directory.as_posix())
            )
        )
    
        # Enable selecting multiple files for stack viewing (with shift/ctrl)
        self.tree_view.setSelectionMode(QAbstractItemView.ExtendedSelection)

        # Connect the double click signal to a slot that opens the file
        self.tree_view.doubleClicked.connect(self.__tree_double_click)

        # Enable context menu for multi selection
        self.tree_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(self.__show_context_menu)

        # Hide the columns for size, type, and last modified
        self.tree_view.setHeaderHidden(True)
        self.tree_view.hideColumn(1)
        self.tree_view.hideColumn(2)
        self.tree_view.hideColumn(3)
        
        self.layout().addWidget(self.tree_view)

    def __tree_double_click(self, index: QModelIndex) -> None:
        """Action on double click in the tree model
        
        Opens the selected file or in the folder
        
        Args:
            index: Index of the selected item in the tree view
        """
        # Note: Need to remap indices from proxy to source for file system operations
        source_index: QModelIndex = self.proxy_model.mapToSource(index)
        file_path: str = self.file_system_model.filePath(source_index)
        if self.file_system_model.isDir(source_index):
            self.tree_view.setRootIndex(index)
            self.folder_chooser.value = file_path
        else:
            print(f"Opening file: {file_path}")
            
            self.viewer.open(file_path)

    def __show_context_menu(self, position: QPoint) -> None:
        """Show a context menu when right-clicking in the tree view"""
        menu = QMenu()
        open_multiple_action = menu.addAction("Open multiple files")
        open_multiple_action.triggered.connect(
            lambda: self.__open_multi_selection(is_stack=False)
        )
        open_as_stack_action = menu.addAction("Open as stack")
        open_as_stack_action.triggered.connect(
            lambda: self.__open_multi_selection(is_stack=True)
        )
        # Show the menu at the cursor position
        menu.exec_(self.tree_view.viewport().mapToGlobal(position))

    def __open_multi_selection(self, is_stack: bool) -> None:
        """Open multiple files in the viewer
        
        The files are selected in the tree view
        
        Args:
            is_stack: If True, the files are opened as a stack
        """
        # The selection model returns the index for every column
        indices: list[QModelIndex] = self.tree_view.selectionModel().selectedIndexes()

        # We simply ignore folders in the multi-selection
        fs_paths: list[str] = [
            self.file_system_model.filePath(self.proxy_model.mapToSource(index)) for index in indices
            if not self.file_system_model.isDir(self.proxy_model.mapToSource(index)) and index.column() == 0
        ]

        # Nothing to do when there is no file selected
        if len(fs_paths) == 0:
            return

        self.viewer.open(fs_paths, stack=is_stack)

class AcquisitionWidget(QWidget):

    name = "Acquisition"

    def __init__(self, viewer: napari.Viewer):
        self.viewer = viewer
        super().__init__()
        
        
        self.layout = QVBoxLayout()
        self.init_browse_dir()  
        self.setup_ui()
        self.setLayout(self.layout)

    def init_browse_dir(self):
        # --------------------------------------------
        # Directory selection
        current_directory: Path = Path(os.getcwd())
        self.layout.addWidget(QLabel("Select Patterns"))
        self.folder_chooser = FileEdit(
            mode=FileDialogMode.EXISTING_DIRECTORY,
            value=current_directory,
        )
        self.layout.addWidget(self.folder_chooser.native)

        def directory_changed(*_) -> None:
            current_directory = Path(self.folder_chooser.value)
            self.tree_view.setRootIndex(
                self.proxy_model.mapFromSource(
                    self.file_system_model.index(current_directory.as_posix())
                )
            )

        self.folder_chooser.line_edit.changed.connect(directory_changed)

        # --------------------------------------------
        # File system abstraction with proxy for search filtering
        self.file_system_model = QFileSystemModel()
        self.file_system_model.setRootPath(QDir.rootPath())
        self.proxy_model = DirectoryFriendlyFilterProxyModel()
        self.proxy_model.setSourceModel(self.file_system_model)

        # Create search box and connect to proxy model
        self.layout.addWidget(QLabel("File filter"))
        self.search_field = QLineEdit()
        # Note: We should agree on the best regex interaction to provide here
        def update_filter(text: str) -> None:
            self.proxy_model.setFilterRegExp(QRegExp(text, Qt.CaseInsensitive))
        self.search_field.textChanged.connect(update_filter)
        search_widget = QWidget()
        search_widget.setLayout(QHBoxLayout())
        search_widget.layout().addWidget(QLabel("Search:"))
        search_widget.layout().addWidget(self.search_field)
        self.layout.addWidget(search_widget)

        # Tree view and image selection
        self.tree_view = QTreeView()
        self.tree_view.setModel(self.proxy_model)
        self.tree_view.setRootIndex(
            self.proxy_model.mapFromSource(
                self.file_system_model.index(current_directory.as_posix())
            )
        )

        # Enable selecting multiple files for stack viewing (with shift/ctrl)
        self.tree_view.setSelectionMode(QAbstractItemView.ExtendedSelection)

        # Connect the double click signal to a slot that opens the file
        self.tree_view.doubleClicked.connect(self.__tree_double_click)

        # Enable context menu for multi selection
        self.tree_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(self.__show_context_menu)

        # Hide the columns for size, type, and last modified
        self.tree_view.setHeaderHidden(True)
        self.tree_view.hideColumn(1)
        self.tree_view.hideColumn(2)
        self.tree_view.hideColumn(3)
        
        self.layout.addWidget(self.tree_view)
    
    def __tree_double_click(self, index: QModelIndex) -> None:
        """Action on double click in the tree model
        
        Opens the selected file or in the folder
        
        Args:
            index: Index of the selected item in the tree view
        """
        # Note: Need to remap indices from proxy to source for file system operations
        source_index: QModelIndex = self.proxy_model.mapToSource(index)
        file_path: str = self.file_system_model.filePath(source_index)
        if self.file_system_model.isDir(source_index):
            self.tree_view.setRootIndex(index)
            self.folder_chooser.value = file_path
            
        else:
            print(f"Opening file: {file_path}")

    def __show_context_menu(self, position: QPoint) -> None:
        """Show a context menu when right-clicking in the tree view"""
        menu = QMenu()
        open_multiple_action = menu.addAction("Open multiple files")
        open_multiple_action.triggered.connect(
            lambda: self.__open_multi_selection(is_stack=False)
        )
        open_as_stack_action = menu.addAction("Open as stack")
        open_as_stack_action.triggered.connect(
            lambda: self.__open_multi_selection(is_stack=True)
        )
        # Show the menu at the cursor position
        menu.exec_(self.tree_view.viewport().mapToGlobal(position))

    def __open_multi_selection(self, is_stack: bool) -> None:
        """Open multiple files in the viewer
        
        The files are selected in the tree view
        
        Args:
            is_stack: If True, the files are opened as a stack
        """
        # The selection model returns the index for every column
        indices: list[QModelIndex] = self.tree_view.selectionModel().selectedIndexes()

        # We simply ignore folders in the multi-selection
        fs_paths: list[str] = [
            self.file_system_model.filePath(self.proxy_model.mapToSource(index)) for index in indices
            if not self.file_system_model.isDir(self.proxy_model.mapToSource(index)) and index.column() == 0
        ]

        # Nothing to do when there is no file selected
        if len(fs_paths) == 0:
            return

    def setup_ui(self):
        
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

        self.load_patterns = Settings(
            "Load Patterns", dtype=bool, initial=False, layout=slayout, write_function=self.set_acquisition_processor
        )

        self.pattern_size = Combo_box(
            "Pattern Size", choices=Order_modes, layout=slayout, write_function=self.set_acquisition_processor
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
            self.h.load_patterns = self.load_patterns.val
            if self.h.load_patterns == True:
                self.h.patterns_folder = self.folder_chooser.value
                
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