#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   make_figures.py
@Author  :   Marcos Obando
@Desc    :   Regenerate the figures used in README.md.

Run from anywhere:

    python docs/make_figures.py            # everything
    python docs/make_figures.py panels     # just the Qt screenshots
    python docs/make_figures.py diagrams   # just the matplotlib figures

The screenshots are taken from the real widget in simulation mode, driving the
same code paths a user does, so they cannot drift away from what the plugin
actually looks like. Writes into docs/images/.
'''

import os
import sys
from pathlib import Path

IMAGES = Path(__file__).resolve().parent / "images"
ORDER = 32
PHANTOM = "camera"


def _quiet_napari():
    """Stop napari's toast notifications from covering the screenshots."""
    try:
        from napari.settings import get_settings

        get_settings().application.gui_notification_level = "none"
    except Exception:  # noqa: BLE001 - only affects cosmetics
        pass


# --------------------------------------------------------------------------
# Qt screenshots
# --------------------------------------------------------------------------


def make_panels():
    """One image per tab, plus the whole window with a reconstruction in it."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from smart_spi_napari.glcompat import ensure_compatible_gl

    ensure_compatible_gl("auto", verbose=False)

    import napari
    from qtpy.QtWidgets import QApplication

    from smart_spi_napari.widget.main import MainWidget

    _quiet_napari()

    viewer = napari.Viewer(show=False)
    viewer.window._qt_window.resize(1280, 860)
    widget = MainWidget(viewer, simulate=True)
    viewer.window.add_dock_widget(widget, name="smart-spi", area="right")

    # Drive the panels the way a user would.
    widget.acquisition_widget.initialize_dmd()
    widget.pattern_widget.pattern_order.combo.setCurrentIndex(3)  # 2**5 = 32
    widget.pattern_widget.shape_in_dmd.val = 200
    widget.pattern_widget.set_dmd_pattern_settings()
    widget.pattern_widget.set_patterns_build()

    # Produce the measurement and reconstruction synchronously, so the figure
    # never races the worker threads. Same calls the buttons make.
    processor = widget.h
    raw = processor.acquire()
    measurement = processor.chopper(
        raw[1, :], raw[0, :], processor.drop_samples
    )
    panel = widget.measurement_widget
    panel.show_image(measurement, fullname="stack", hold=True)
    panel.show_image(
        processor.reconstruct(measurement.flatten()),
        fullname="reconstruction (backprojection)",
        hold=True,
    )
    QApplication.processEvents()
    panel.refresh_plot()

    titles = {
        "Acquisition": "panel-acquisition.png",
        "Patterns": "panel-patterns.png",
        "Measure": "panel-measure.png",
        "Reconstruct": "panel-reconstruct.png",
    }

    widget.setFixedWidth(400)
    for index in range(widget.count()):
        widget.setCurrentIndex(index)
        QApplication.processEvents()
        name = titles.get(widget.tabText(index))
        if name:
            widget.grab().save(str(IMAGES / name))
            print(f"  wrote {name}")
    widget.setMinimumWidth(0)
    widget.setMaximumWidth(16777215)

    # Whole window, on the Measure tab, with the reconstruction shown.
    widget.setCurrentIndex(2)
    viewer.layers.selection.active = viewer.layers["stack"]
    viewer.reset_view()
    QApplication.processEvents()

    import imageio.v3 as iio

    iio.imwrite(str(IMAGES / "overview.png"), viewer.window.screenshot(flash=False))
    print("  wrote overview.png")
    viewer.close()


# --------------------------------------------------------------------------
# matplotlib diagrams
# --------------------------------------------------------------------------


def make_diagrams():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from smart_spi_napari.hardware import SimulatedDAQ, load_phantom
    from smart_spi_napari.processors.AcquisitionProcessor import (
        AcquisitionProcessor,
    )
    from smart_spi_napari.processors.patternGeneration import CSpattern

    processor = AcquisitionProcessor(simulate=True, phantom=PHANTOM)
    processor.pattern_size = ORDER
    processor.number_of_patterns = ORDER**2
    processor.p = CSpattern("hadamard", ORDER)
    daq = SimulatedDAQ(phantom=PHANTOM, noise=0.0)

    raw = daq.read(n_patterns=ORDER**2, patterns=processor.p)
    measurement = processor.chopper(
        raw[1, :], raw[0, :], processor.drop_samples
    )
    truth = load_phantom(PHANTOM, ORDER)

    # -- the acquisition pipeline ------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    fig.patch.set_facecolor("white")

    axes[0].imshow(truth, cmap="gray")
    axes[0].set_title("1. Object\n(on the sample stage)", fontsize=11)

    pattern = processor.p.Mmatrix[5].reshape(ORDER, ORDER)
    axes[1].imshow(pattern, cmap="gray")
    axes[1].set_title(
        f"2. Pattern k on the DMD\n({ORDER}x{ORDER}, {ORDER**2} of them)",
        fontsize=11,
    )

    window = 400
    axes[2].plot(raw[0, :window], lw=1.0, color="tab:blue", label="trigger")
    axes[2].set_ylabel("trigger", color="tab:blue", fontsize=9)
    detector = axes[2].twinx()
    # Own axis: the detector signal is a fraction of a volt next to a 0/1
    # trigger, so on a shared scale it is a flat line.
    detector.plot(raw[1, :window], lw=1.0, color="tab:orange")
    detector.set_ylabel("detector", color="tab:orange", fontsize=9)
    detector.tick_params(labelsize=8)
    axes[2].set_title("3. NI-DAQ trace\n(one pulse per pattern)", fontsize=11)
    axes[2].set_xlabel("sample")

    # The all-ones Hadamard pattern gives one huge DC value; clip to
    # percentiles so the rest of the measurement is visible at all.
    lo, hi = np.percentile(measurement, [2, 98])
    axes[3].imshow(measurement, cmap="viridis", vmin=lo, vmax=hi)
    axes[3].set_title(
        "4. Chopped measurement\n(one value per pattern)", fontsize=11
    )

    axes[4].imshow(processor.reconstruct(measurement.flatten()), cmap="gray")
    axes[4].set_title("5. Reconstruction\n(backprojection)", fontsize=11)

    for ax in (axes[0], axes[1], axes[3], axes[4]):
        ax.set_xticks([])
        ax.set_yticks([])
    axes[2].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES / "workflow.png", dpi=110, facecolor="white")
    plt.close(fig)
    print("  wrote workflow.png")

    # -- reconstruction methods --------------------------------------------
    noisy_daq = SimulatedDAQ(phantom=PHANTOM, noise=0.004, seed=3)
    noisy_raw = noisy_daq.read(n_patterns=ORDER**2, patterns=processor.p)
    noisy = processor.chopper(
        noisy_raw[1, :], noisy_raw[0, :], processor.drop_samples
    )

    methods = [
        ("backprojection", {}, "Backprojection"),
        ("ridge", {"alpha": 0.05}, "Ridge (alpha=0.05)"),
        ("tv", {"weight": 0.02, "iterations": 40}, "TV (weight=0.02)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    fig.patch.set_facecolor("white")
    for row, (data, label) in enumerate(
        [(measurement, "no noise"), (noisy, "noise sigma=0.004")]
    ):
        axes[row, 0].imshow(truth, cmap="gray")
        axes[row, 0].set_ylabel(label, fontsize=11)
        axes[row, 0].set_title("Target" if row == 0 else "", fontsize=11)
        for col, (method, params, title) in enumerate(methods, start=1):
            image = processor.reconstruct(
                data.flatten(), method=method, **params
            )
            rmse = float(np.sqrt(((image - truth) ** 2).mean()))
            axes[row, col].imshow(image, cmap="gray")
            axes[row, col].set_title(
                f"{title}\nRMSE {rmse:.3f}" if row == 0 else f"RMSE {rmse:.3f}",
                fontsize=11,
            )
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(IMAGES / "methods.png", dpi=110, facecolor="white")
    plt.close(fig)
    print("  wrote methods.png")

    # -- simulation targets -------------------------------------------------
    names = ["camera", "astronaut", "shepp-logan", "coins", "cell", "blobs"]
    fig, axes = plt.subplots(1, len(names), figsize=(2.1 * len(names), 2.5))
    fig.patch.set_facecolor("white")
    for ax, name in zip(axes, names):
        ax.imshow(load_phantom(name, 64), cmap="gray")
        ax.set_title(name, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(IMAGES / "phantoms.png", dpi=110, facecolor="white")
    plt.close(fig)
    print("  wrote phantoms.png")


def main(argv):
    what = argv[1] if len(argv) > 1 else "all"
    IMAGES.mkdir(parents=True, exist_ok=True)
    if what in ("all", "diagrams"):
        print("diagrams:")
        make_diagrams()
    if what in ("all", "panels"):
        print("panels:")
        make_panels()
    print(f"figures in {IMAGES}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
