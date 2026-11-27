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

from ..processors.reconstruction import DIFFUSION_PRIORS, available_methods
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
    "backprojection": "Pseudo-inverse of the pattern matrix (M.T @ y for "
    "Hadamard). Exact without noise; no regularisation.",
    "ridge": "Tikhonov-regularised pseudo-inverse. Helps on non-orthogonal or "
    "undersampled pattern sets; on full Hadamard it only rescales.",
    "tv": "Total variation via FISTA. Edge preserving, best on noisy data; "
    "slower.",
    "dpir": "Deep Plug-and-Play (HQS + DRUNet). Raise the noise level on "
    "noisy data; lower it to trust the measurement more.",
    "dps": "Diffusion Posterior Sampling with the selected diffusion prior; "
    "resampled to the pattern size when it differs.",
    "dds": "Decomposed Diffusion Sampling (DDNM) with the selected diffusion "
    "prior; resampled to the pattern size when it differs.",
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
        "dpir": ("dpir_noise",),
        "dps": ("diffusion_prior", "dps_guidance", "diffusion_samples"),
        "dds": ("diffusion_prior", "diffusion_samples"),
    }

    #: Diffusion prior combo entries -> keys understood by the processor.
    _PRIORS = ["auto", *DIFFUSION_PRIORS]

    #: Spin-box settings, enabled per method through _USES.
    _SPINBOXES = (
        "ridge_alpha", "tv_weight", "tv_iterations", "dpir_noise",
        "dps_guidance", "diffusion_samples",
    )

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
        self.dpir_noise = Settings(
            "DPIR noise level",
            dtype=float,
            initial=self.h.dpir_noise,
            spinbox_decimals=3,
            spinbox_step=0.005,
            layout=params.content_layout,
            write_function=self.apply,
        )
        self.diffusion_prior = Combo_box(
            "Diffusion prior",
            choices=[
                "Auto (closest size)",
                *(f"{k.upper() if k == 'mnist' else k.capitalize()} "
                  f"({size}x{size})"
                  for k, (_, size) in DIFFUSION_PRIORS.items()),
            ],
            layout=params.content_layout,
            write_function=self.apply,
        )
        self.dps_guidance = Settings(
            "DPS guidance",
            dtype=float,
            initial=self.h.dps_guidance,
            spinbox_decimals=2,
            spinbox_step=0.1,
            layout=params.content_layout,
            write_function=self.apply,
        )
        self.diffusion_samples = Settings(
            "Posterior samples",
            dtype=int,
            initial=self.h.diffusion_samples,
            vmin=1,
            vmax=64,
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
        self.h.dpir_noise = self.dpir_noise.val
        self.h.diffusion_prior = self._PRIORS[self.diffusion_prior.val]
        self.h.dps_guidance = self.dps_guidance.val
        self.h.diffusion_samples = max(1, int(self.diffusion_samples.val))

        used = self._USES.get(method, ())
        for name in self._SPINBOXES:
            getattr(self, name).sbox.setEnabled(name in used)
        self.diffusion_prior.combo.setEnabled("diffusion_prior" in used)

        self.hint.setText(RECONSTRUCTION_HINTS.get(method, ""))

    def _next_layer_name(self, base):
        """``base`` for the first run, then ``base #n``, n one past the highest
        number still in the viewer (``base`` itself counts as 1)."""
        numbers = []
        for layer in self.viewer.layers:
            name = layer.name
            suffix = name[len(base):]
            if name == base:
                numbers.append(1)
            elif name.startswith(base) and suffix.startswith(" #") and suffix[2:].isdigit():
                numbers.append(int(suffix[2:]))
        return f"{base} #{max(numbers) + 1}" if numbers else base

    def reconstruct(self):
        source = self._source
        if source is None or len(self.viewer.layers) == 0:
            self._report(RuntimeError("Acquire or open a measurement first."))
            return

        method = self.selected_method()
        measured = source._layer
        measurement = measured.data.flatten()

        def update_acquisition_image(stack):
            # A new layer per run, numbered per method, so runs (e.g. DPS
            # with different guidance) stack up instead of overwriting.
            name = self._next_layer_name(f"reconstruction ({method})")
            source.show_image(stack, fullname=name)
            # Adding a layer selects it; give the selection back to the
            # measurement so pressing Reconstruct again (e.g. with another
            # method) reconstructs the data, not the previous result.
            if measured in self.viewer.layers:
                self.viewer.layers.selection.active = measured
            print(f"Reconstruction completed with {method}: {name}")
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
