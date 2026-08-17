#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   pattern.py
@Author  :   Marcos Obando
@Desc    :   What gets projected: pattern basis, geometry on the DMD, and the
             sequence currently loaded onto the device.
'''

import os
from enum import Enum
from pathlib import Path

import napari
from magicgui.types import FileDialogMode
from magicgui.widgets import FileEdit
from qtpy.QtWidgets import QListWidget, QPushButton, QVBoxLayout, QWidget

from .style import HintLabel, SectionBox, plugin_font
from .widget_settings import Combo_box, Settings

__all__ = [
    "PatternWidget",
    "Order_modes",
    "Pattern_modes",
    "PATTERN_TYPE_NAMES",
    "PATTERN_LABELS",
]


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


#: GUI pattern mode -> the pType string CSpattern understands.
PATTERN_TYPE_NAMES = {
    Pattern_modes.Hadamard.value: "hadamard",
    Pattern_modes.ScrambledHadamard.value: "scrambledh",
    Pattern_modes.Random.value: "bernoulli",
}

PATTERN_LABELS = {
    Pattern_modes.Hadamard.value: "Hadamard",
    Pattern_modes.ScrambledHadamard.value: "Scrambled Hadamard",
    Pattern_modes.Random.value: "Random",
}


class PatternWidget(QWidget):
    """
    Choose a pattern basis and order, place it on the DMD, and load it.
    """

    name = "Patterns"

    def __init__(self, acquisition, viewer: napari.Viewer, report=None):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        self._report = report or (lambda exc: print(f"smart-spi: {exc}"))

        layout = QVBoxLayout()
        layout.setSpacing(8)

        # -- basis ----------------------------------------------------------
        basis = SectionBox("Pattern set", viewer=viewer)
        self.pattern_order = Combo_box(
            "Pattern order",
            choices=Order_modes,
            layout=basis.content_layout,
            write_function=self.update_selection,
        )
        self.pattern_type = Combo_box(
            "Pattern type",
            choices=Pattern_modes,
            layout=basis.content_layout,
            write_function=self.update_selection,
        )
        self.summary = HintLabel("", viewer=viewer)
        basis.addWidget(self.summary)

        self.build_patterns_button = QPushButton("Build and load patterns")
        self.build_patterns_button.setProperty("smartspi", "primary")
        self.build_patterns_button.setFont(plugin_font("body", viewer))
        self.build_patterns_button.clicked.connect(self.set_patterns_build)
        basis.addWidget(self.build_patterns_button)
        layout.addWidget(basis)

        # -- geometry -------------------------------------------------------
        geometry = SectionBox("Placement on the DMD", viewer=viewer)
        self.shape_in_dmd = Settings(
            "Square pattern shape [pixels]",
            dtype=int,
            initial=350,
            layout=geometry.content_layout,
            write_function=self.set_dmd_pattern_settings,
        )
        self.rotate_stack = Settings(
            "Rotate stack [deg]",
            dtype=float,
            initial=0,
            layout=geometry.content_layout,
            write_function=self.set_dmd_pattern_settings,
        )
        self.xcenter = Settings(
            "X center [pixels]",
            dtype=int,
            initial=512,
            layout=geometry.content_layout,
            write_function=self.set_dmd_pattern_settings,
        )
        self.ycenter = Settings(
            "Y center [pixels]",
            dtype=int,
            initial=384,
            layout=geometry.content_layout,
            write_function=self.set_dmd_pattern_settings,
        )
        self.invert_patterns_button = Settings(
            "Invert patterns",
            dtype=bool,
            initial=False,
            layout=geometry.content_layout,
            write_function=self.invert_patterns,
        )
        self.set_parameters_button = QPushButton("Set parameters")
        self.set_parameters_button.clicked.connect(
            self.set_dmd_pattern_settings
        )
        geometry.addWidget(self.set_parameters_button)
        geometry.addWidget(
            HintLabel(
                "Applied the next time patterns are built.", viewer=viewer
            )
        )
        layout.addWidget(geometry)

        # -- loaded sequences ------------------------------------------------
        sequences = SectionBox("Loaded sequences", viewer=viewer)
        self.list_widget = QListWidget()
        # Bounded: it holds a handful of entries and would otherwise stretch to
        # fill the panel, pushing the buttons below it out of sight.
        self.list_widget.setMinimumHeight(56)
        self.list_widget.setMaximumHeight(110)
        sequences.addWidget(self.list_widget)

        current_directory: Path = Path(os.getcwd())
        self.folder_chooser = FileEdit(
            mode=FileDialogMode.EXISTING_DIRECTORY,
            value=current_directory,
        )
        sequences.addWidget(self.folder_chooser.native)

        self.select_patterns_button = QPushButton(
            "Load sequence from folder..."
        )
        self.select_patterns_button.clicked.connect(
            self.load_sequence_from_folder
        )
        sequences.addWidget(self.select_patterns_button)

        self.clear_patterns_button = QPushButton("Clear sequences")
        self.clear_patterns_button.clicked.connect(self.clear_sequences)
        sequences.addWidget(self.clear_patterns_button)
        layout.addWidget(sequences)

        layout.addStretch(1)
        self.setLayout(layout)

        self.update_selection()

    # -- selection ---------------------------------------------------------

    def _pattern_description(self):
        """(CSpattern pType, label) for the current combo box selection."""
        mode = self.pattern_type.val
        order = self.pattern_order.val + 2
        label = PATTERN_LABELS.get(mode, "Unknown")
        return PATTERN_TYPE_NAMES.get(mode), f"{label} - order {order}"

    def update_selection(self):
        """Refresh the summary line when a combo box changes."""
        sequence_type, label = self._pattern_description()
        self.patterns_type_str = label
        self.sequence_type = sequence_type

        size = 2 ** (self.pattern_order.val + 2)
        self.summary.setText(
            f"{size}x{size} pixels, {size * size} patterns to project."
        )

    # -- actions -----------------------------------------------------------

    def set_patterns_build(self):
        sequence_type, label = self._pattern_description()
        if sequence_type is None:
            self._report(ValueError("Unknown pattern type selected."))
            return

        self.patterns_type_str = label
        self.sequence_type = sequence_type
        self.h.sequence_type = sequence_type
        self.h.pattern_size = 2 ** (self.pattern_order.val + 2)
        self.h.number_of_patterns = self.h.pattern_size**2

        try:
            self.h.build_sequence()
            self.h.load_current_sequence()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)
            return

        self.list_widget.addItem(self.patterns_type_str)
        self.list_widget.show()

    def set_dmd_pattern_settings(self):
        self.h.rotation_pattern = self.rotate_stack.val
        self.h.pattern_size_dmd = self.shape_in_dmd.val
        self.h.x_center = self.xcenter.val
        self.h.y_center = self.ycenter.val
        self.h.pattern_order = self.pattern_order.val
        self.h.number_of_patterns = 2 ** (self.pattern_order.val + 2) * 2 ** (
            self.pattern_order.val + 2
        )

    def invert_patterns(self):
        self.h.invert = self.invert_patterns_button.val
        if not self.h.dmd_connected or self.h.dmd1.numSeqLoaded == 0:
            # Nothing loaded yet; the setting is applied when the sequence is.
            return
        try:
            self.h.set_sequence()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)

    def load_sequence_from_folder(self):
        patterns_folder = str(self.folder_chooser.value)

        self.h.pattern_folder = patterns_folder
        try:
            self.h.build_sequence(load_from_folder=True)
            self.h.load_current_sequence()
            self.h.set_sequence()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)
            return

        self.list_widget.addItem(patterns_folder)
        self.list_widget.show()

    def clear_sequences(self):
        try:
            self.h.release_sequence()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)
            return
        self.list_widget.clear()
