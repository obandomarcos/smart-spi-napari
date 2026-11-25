#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   reconstruction.py
@Author  :   Marcos Obando
@Desc    :   Pick a reconstruction method, set its parameters, run it.
'''

import gc
from enum import Enum

import napari
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QPushButton, QVBoxLayout, QWidget

from ..processors.reconstruction import available_methods
from .style import HintLabel, SectionBox, plugin_font
from .widget_settings import Combo_box, Settings

# Only used to free GPU memory after a reconstruction; the plugin works
# without it, so it stays optional.
try:
    import torch
except ImportError:  # pragma: no cover - torch is not a hard requirement
    torch = None

__all__ = [
    "ReconstructionWidget",
    "Reconstruction_modes",
    "RECONSTRUCTION_HINTS",
]


class Reconstruction_modes(Enum):
    """Order must match reconstruction.available_methods()."""

    Backprojection = 0
    Ridge = 1
    TV = 2
    DPIR = 3
    DPS = 4
    DDS = 5


#: One-line hint shown under the method combo box.
RECONSTRUCTION_HINTS = {
    "backprojection": "Adjoint M.T @ y. Exact for Hadamard without noise; no "
    "regularisation.",
    "ridge": "Tikhonov least squares. Helps on non-orthogonal or undersampled "
    "pattern sets; on full Hadamard it only rescales.",
    "tv": "Total variation via FISTA. Edge preserving, best on noisy data; "
    "slower.",
    "dpir": "Deep Plug-and-Play with DRUNet denoiser. Requires SMARTSPI_DRUNET_PATH.",
    "dps": "Diffusion Posterior Sampling. Requires SMARTSPI_DIFFUSION_PATH.",
    "dds": "Decomposed Diffusion Sampling (DDNM). Requires SMARTSPI_DIFFUSION_PATH.",
}


def _free_memory():
    """Drop references and, if torch is installed, the CUDA cache."""
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class ReconstructionWidget(QWidget):
    """
    Choose the reconstruction method and its parameters, and run it.

    Parameters that do not apply to the current method are greyed out rather
    than hidden, so the layout does not jump around while comparing methods.
    """

    name = "Reconstruction"

    #: Which settings each method actually reads.
    _USES = {
        "ridge": ("ridge_alpha",),
        "tv": ("tv_weight", "tv_iterations"),
    }

    def __init__(
        self, acquisition, viewer: napari.Viewer, report=None, source=None
    ):
        self.viewer = viewer
        super().__init__()

        self.h = acquisition
        self._report = report or (lambda exc: print(f"smart-spi: {exc}"))
        # Where the measurement comes from and where results are shown; the
        # measurement panel owns the layers.
        self._source = source

        layout = QVBoxLayout()
        layout.setSpacing(8)

        method_box = SectionBox("Method", viewer=viewer)
        self.method = Combo_box(
            "Method",
            choices=Reconstruction_modes,
            layout=method_box.content_layout,
            write_function=self.apply,
        )
        self.hint = HintLabel("", viewer=viewer)
        method_box.addWidget(self.hint)
        layout.addWidget(method_box)

        params = SectionBox("Parameters", viewer=viewer)
        self.ridge_alpha = Settings(
            "Ridge alpha",
            dtype=float,
            initial=self.h.ridge_alpha,
            spinbox_decimals=4,
            spinbox_step=0.01,
            layout=params.content_layout,
            write_function=self.apply,
        )
        self.tv_weight = Settings(
            "TV weight",
            dtype=float,
            initial=self.h.tv_weight,
            spinbox_decimals=4,
            spinbox_step=0.005,
            layout=params.content_layout,
            write_function=self.apply,
        )
        self.tv_iterations = Settings(
            "TV iterations",
            dtype=int,
            initial=self.h.tv_iterations,
            layout=params.content_layout,
            write_function=self.apply,
        )
        params.addWidget(
            HintLabel(
                "Only the settings the selected method uses stay enabled.",
                viewer=viewer,
            )
        )
        layout.addWidget(params)

        run = SectionBox("Run", viewer=viewer)
        self.reconstruct_image_button = QPushButton("Reconstruct image")
        self.reconstruct_image_button.setProperty("smartspi", "primary")
        self.reconstruct_image_button.setFont(plugin_font("body", viewer))
        self.reconstruct_image_button.clicked.connect(self.reconstruct)
        run.addWidget(self.reconstruct_image_button)
        run.addWidget(
            HintLabel(
                "Reconstructs the selected layer into its own layer per "
                "method, so results can be compared.",
                viewer=viewer,
            )
        )
        layout.addWidget(run)

        layout.addStretch(1)
        self.setLayout(layout)
        self.apply()

    def selected_method(self):
        """Method key for the current combo box entry."""
        methods = available_methods()
        index = self.method.val
        if 0 <= index < len(methods):
            return methods[index]
        return methods[0]

    def apply(self):
        """Push the selection onto the processor and update what is enabled."""
        method = self.selected_method()
        self.h.reconstruction_method = method
        self.h.ridge_alpha = self.ridge_alpha.val
        self.h.tv_weight = self.tv_weight.val
        self.h.tv_iterations = self.tv_iterations.val

        used = self._USES.get(method, ())
        for name in ("ridge_alpha", "tv_weight", "tv_iterations"):
            getattr(self, name).sbox.setEnabled(name in used)

        self.hint.setText(RECONSTRUCTION_HINTS.get(method, ""))

    def reconstruct(self):
        source = self._source
        if source is None or len(self.viewer.layers) == 0:
            self._report(RuntimeError("Acquire or open a measurement first."))
            return

        method = self.selected_method()
        measurement = source._layer.data.flatten()

        def update_acquisition_image(stack):
            # One layer per method, updated in place, so methods can be
            # compared side by side instead of overwriting each other.
            source.show_image(
                stack, fullname=f"reconstruction ({method})", hold=True
            )
            print(f"Reconstruction completed with {method}")
            source.refresh_plot()
            _free_memory()

        @thread_worker(
            connect={
                "returned": update_acquisition_image,
                "errored": self._report,
            },
        )
        def _rec():
            return self.h.reconstruct(measurement, method=method)

        _rec()
