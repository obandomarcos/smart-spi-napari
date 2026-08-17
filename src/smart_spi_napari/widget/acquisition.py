#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   acquisition.py
@Author  :   Marcos Obando
@Desc    :   Devices and detector sampling: DMD connection and NI-DAQ settings.

Everything here is about *how the acquisition runs* rather than what is
projected -- see pattern.py for that.
'''

import napari
import numpy as np
from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget

from .style import HintLabel, SectionBox, StatusLabel, plugin_font
from .widget_settings import Combo_box, Settings

__all__ = ["AcquisitionWidget"]


class AcquisitionWidget(QWidget):
    """
    DMD connection plus NI-DAQ channels and sampling.

    Parameters
    ----------
    acquisition : AcquisitionProcessor
        Processor the settings are written to.
    viewer : napari.Viewer
        Used for theming only.
    report : callable or None
        Called with an exception when an action fails; the parent shows it.
    """

    name = "Acquisition"

    def __init__(self, acquisition, viewer: napari.Viewer, report=None):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        self._report = report or (lambda exc: print(f"smart-spi: {exc}"))

        layout = QVBoxLayout()
        layout.setSpacing(8)

        layout.addWidget(
            StatusLabel(
                self._mode_text(),
                viewer=viewer,
                state="simulation" if self.h.simulate else None,
            )
        )

        # -- device ---------------------------------------------------------
        device = SectionBox("Device", viewer=viewer)
        self.initialize_dmd_button = QPushButton("Initialize DMD")
        self.initialize_dmd_button.setProperty("smartspi", "primary")
        self.initialize_dmd_button.setFont(plugin_font("body", viewer))
        self.initialize_dmd_button.clicked.connect(self.initialize_dmd)
        device.addWidget(self.initialize_dmd_button)

        self.close_dmd_button = QPushButton("Close DMD")
        self.close_dmd_button.clicked.connect(self.close_dmd)
        device.addWidget(self.close_dmd_button)

        device.addWidget(
            HintLabel(
                "Connect before building a pattern sequence.", viewer=viewer
            )
        )
        layout.addWidget(device)

        # -- detector -------------------------------------------------------
        daq = SectionBox("Detector (NI-DAQ)", viewer=viewer)
        self.sample_rate = Settings(
            "Sample rate [Hz]",
            dtype=np.int64,
            initial=1000,
            vmax=2**17 - 1,
            layout=daq.content_layout,
            write_function=self.set_daq_parameters,
        )
        self.samples = Settings(
            "# of samples",
            dtype=int,
            initial=1000,
            layout=daq.content_layout,
            write_function=self.set_daq_parameters,
        )

        self.channels = self.enumerate_devices()
        choices = self.channels if self.channels else ["<no device found>"]
        self.trigger_channel = Combo_box(
            "Trigger channel",
            choices=choices,
            layout=daq.content_layout,
            write_function=self.set_daq_parameters,
        )
        self.signal_channel = Combo_box(
            "Signal channel",
            choices=choices,
            layout=daq.content_layout,
            write_function=self.set_daq_parameters,
        )

        self.select_parameters_daq_button = QPushButton("Set DAQ parameters")
        self.select_parameters_daq_button.clicked.connect(
            self.set_daq_parameters
        )
        daq.addWidget(self.select_parameters_daq_button)

        if not self.channels:
            daq.addWidget(
                HintLabel(
                    "No NI-DAQ device found. Run with --simulate to use the "
                    "simulated detector.",
                    viewer=viewer,
                )
            )
        layout.addWidget(daq)

        # -- timing ---------------------------------------------------------
        timing = SectionBox("Timing", viewer=viewer)
        self.timing = Settings(
            "Projection time [ms]",
            dtype=float,
            initial=1,
            layout=timing.content_layout,
            write_function=self.set_timing,
        )
        timing.addWidget(
            HintLabel(
                "How long each pattern is displayed; one trigger pulse per "
                "pattern is sampled at the rate above.",
                viewer=viewer,
            )
        )
        layout.addWidget(timing)

        layout.addStretch(1)
        self.setLayout(layout)

        # Seed the processor with the shown selection, so a measurement works
        # without having to press "Set DAQ parameters" first.
        if len(self.channels) > 1:
            self.signal_channel.combo.setCurrentIndex(1)
        self.set_daq_parameters()
        self.set_timing()

    def _mode_text(self):
        if self.h.simulate:
            target = getattr(self.h.daq, "phantom", "?")
            if not isinstance(target, str):
                target = "custom image"
            return (
                "SIMULATION — no DMD or NI-DAQ hardware in use\n"
                f"Imaging target: {target}"
            )
        return "Hardware — Vialux DMD + NI-DAQ"

    # -- device ------------------------------------------------------------

    def initialize_dmd(self):
        try:
            self.h.init_dmd()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)

    def close_dmd(self):
        try:
            self.h.close_dmd()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)

    # -- settings ----------------------------------------------------------

    def set_daq_parameters(self):
        """Push the DAQ settings onto the processor."""
        self.h.sample_rate = self.sample_rate.val
        self.h.samples = self.samples.val
        if not self.channels:
            return
        self.h.trigger_channel = self.channels[self.trigger_channel.val]
        self.h.signal_channel = self.channels[self.signal_channel.val]

    def set_timing(self):
        """
        Push the projection time onto the processor, and to the device once a
        sequence exists (before that there is nothing to time).
        """
        self.h.sequence_time = self.timing.val
        if not self.h.dmd_connected or self.h.dmd1.numSeqLoaded == 0:
            return
        try:
            self.h.dmd1.setTiming(self.h.sequence_time)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._report(exc)

    def enumerate_devices(self):
        """Channels offered by the active DAQ backend, real or simulated."""
        return self.h.list_daq_channels()
