#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   launch.py
@Author  :   Marcos Obando
@Desc    :   Entry point for the SMART-SPI napari plugin.

Installed as the ``smart-spi`` command:

    smart-spi                 open napari with the plugin docked
                              (simulated backends if no hardware is present)
    smart-spi --simulate      force the simulated DMD / NI-DAQ
    smart-spi --hardware      force the real devices
    smart-spi --check         build the widget off-screen, print a report and
                              exit -- no window, usable in CI
    smart-spi --self-test     run a full simulated acquire/reconstruct with no
                              napari or Qt involved at all
'''

import argparse
import os
import sys

from . import __version__
from .glcompat import ensure_compatible_gl
from .hardware import (
    DEFAULT_PHANTOM,
    available_phantoms,
    missing_hardware_requirements,
    resolve_simulate,
)
from .processors.matrix_cache import (
    cache_dir,
    cached_kinds,
    clear_cache,
    precompute,
)

__all__ = ["main", "build_parser", "launch", "self_test"]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="smart-spi",
        description="Launch napari with the SMART-SPI acquisition widget.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--simulate",
        dest="simulate",
        action="store_true",
        default=None,
        help="Use simulated DMD and NI-DAQ backends (no drivers needed).",
    )
    mode.add_argument(
        "--hardware",
        dest="simulate",
        action="store_false",
        help="Use the real Vialux DMD and NI-DAQ. Requires Windows + drivers.",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Std-dev of the noise added to the simulated detector signal.",
    )
    parser.add_argument(
        "--phantom",
        default=None,
        metavar="NAME_OR_PATH",
        help="Object the simulation images: a bundled sample name "
        f"({', '.join(available_phantoms())}), or a path to your own image. "
        f"Default: {DEFAULT_PHANTOM}.",
    )
    parser.add_argument(
        "--list-phantoms",
        action="store_true",
        help="List the built-in simulation targets and exit.",
    )
    parser.add_argument(
        "--build-matrices",
        nargs="?",
        const="4,8,16,32,64",
        metavar="ORDERS",
        help="Build and cache the measurement matrices, then exit, so they do "
        "not have to be generated during an experiment. Optionally give a "
        "comma-separated list of orders (default 4,8,16,32,64).",
    )
    parser.add_argument(
        "--matrix-kinds",
        default=None,
        metavar="KINDS",
        help="Comma-separated pattern types to build with --build-matrices "
        f"(default: {','.join(cached_kinds())}).",
    )
    parser.add_argument(
        "--clear-matrix-cache",
        action="store_true",
        help="Delete every cached measurement matrix and exit.",
    )
    parser.add_argument(
        "--safe-gl",
        dest="safe_gl",
        action="store_const",
        const="on",
        default="auto",
        help="Disable vispy's gl+ backend, which crashes napari on some "
        "Linux/WSL OpenGL stacks. Auto-detected by default.",
    )
    parser.add_argument(
        "--no-safe-gl",
        dest="safe_gl",
        action="store_const",
        const="off",
        help="Never disable gl+, even if the OpenGL probe says it is broken.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Build the widget off-screen, report status and exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a simulated acquisition end to end without napari or Qt.",
    )
    parser.add_argument(
        "--version", action="version", version=f"smart-spi-napari {__version__}"
    )
    return parser


def _describe_mode(simulate):
    if simulate:
        reasons = missing_hardware_requirements()
        detail = "; ".join(reasons) if reasons else "requested"
        return f"simulated DMD + NI-DAQ ({detail})"
    return "real hardware (Vialux DMD + NI-DAQ)"


def self_test(simulate=True, order=4, noise=0.0, phantom=None):
    """
    Drive one full acquisition through the processor with no GUI.

    Builds a sequence, acquires, chops the trigger-gated signal and
    reconstructs. Returns the reconstructed image. Raises if any step fails.
    """
    from .processors.AcquisitionProcessor import AcquisitionProcessor

    processor = AcquisitionProcessor(
        simulate=simulate, noise=noise, phantom=phantom
    )
    processor.pattern_size = order
    processor.number_of_patterns = order**2
    processor.pattern_size_dmd = 4 * order
    processor.sequence_type = "hadamard"

    processor.init_dmd()
    processor.build_sequence()
    processor.load_current_sequence()
    processor.set_sequence()

    raw = processor.acquire()
    measurement = processor.chopper(raw[1, :], raw[0, :], processor.drop_samples)
    image = processor.reconstruct(measurement.flatten())
    processor.close_dmd()
    return image


def _run_self_test(args):
    import numpy as np

    from .hardware import DEFAULT_PHANTOM, load_phantom

    # Every pattern is padded to the full 1024x768 DMD panel, so memory grows
    # as order**2 * 768 KB. 16 keeps the check under a second of compute and
    # half a gigabyte while still imaging a recognisable picture.
    order = 16
    phantom = args.phantom or DEFAULT_PHANTOM
    print(
        f"Running simulated acquisition of '{phantom}', "
        f"Hadamard order {order} ({order**2} patterns)..."
    )
    image = self_test(
        simulate=True, order=order, noise=args.noise, phantom=phantom
    )

    expected = load_phantom(phantom, order)
    recovered = image / np.abs(image).max()
    expected_n = expected / np.abs(expected).max()
    error = float(np.abs(recovered - expected_n).max())

    print(f"  reconstructed shape : {image.shape}")
    print(f"  max abs deviation   : {error:.2e}")
    # Reconstruction is R = p + M.T @ noise, so each pixel accumulates order**2
    # noise terms and the error grows like order * sigma.
    tolerance = 0.05 + 4 * order * args.noise
    if error > tolerance:
        print(f"FAIL: reconstruction does not match the phantom (>{tolerance:.2e})")
        return 1
    print("OK: acquire -> chop -> reconstruct recovers the phantom.")
    return 0


def _run_build_matrices(args):
    """Precompute measurement matrices so an experiment never waits for them."""
    try:
        orders = [int(part) for part in args.build_matrices.split(",") if part]
    except ValueError:
        print(f"Could not read orders from '{args.build_matrices}'.")
        return 1

    kinds = cached_kinds()
    if args.matrix_kinds:
        kinds = [k.strip() for k in args.matrix_kinds.split(",") if k.strip()]
        unknown = [k for k in kinds if k not in cached_kinds()]
        if unknown:
            print(
                f"Unknown pattern type(s): {', '.join(unknown)}. "
                f"Known: {', '.join(cached_kinds())}"
            )
            return 1

    print(f"Caching matrices in {cache_dir()}")
    print(f"  kinds  : {', '.join(kinds)}")
    print(f"  orders : {', '.join(str(o) for o in orders)}")
    entries = precompute(kinds=kinds, orders=orders)

    total = sum(size for *_rest, size in entries)
    print(f"{len(entries)} matrices cached, {total / 2**20:.1f} MB total.")
    return 0


def _run_check(args, simulate):
    """Build the viewer + widget off-screen so a failure shows up in CI."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    ensure_compatible_gl(args.safe_gl)
    try:
        import napari
    except ImportError as exc:
        print(f"FAIL: napari is not installed ({exc}).")
        print("      Install it with: pip install 'smart-spi-napari[gui]'")
        return 1

    from .widget.main import MainWidget

    viewer = napari.Viewer(show=False)
    try:
        try:
            widget = MainWidget(viewer, simulate=simulate, phantom=args.phantom)
        except RuntimeError as exc:
            print(f"FAIL: {exc}")
            return 1
        viewer.window.add_dock_widget(widget, name="smart-spi-napari")
        print("OK: widget built and docked.")
        print(f"  mode          : {_describe_mode(widget.simulate)}")
        print(f"  DMD backend   : {type(widget.h.dmd1).__name__}")
        print(f"  DAQ backend   : {type(widget.h.daq).__name__}")
        print(f"  DAQ channels  : {widget.h.list_daq_channels() or '<none>'}")
        if widget.simulate:
            print(f"  imaging target: {widget.h.daq.phantom}")
        print(f"  tabs          : {[widget.tabText(i) for i in range(widget.count())]}")
    finally:
        viewer.close()
    return 0


def launch(simulate=None, noise=0.0, safe_gl="auto", phantom=None):
    """Open a napari viewer with the SMART-SPI widget docked."""
    # Must happen before napari imports its vispy visuals.
    ensure_compatible_gl(safe_gl)

    import napari

    from .widget.main import MainWidget

    viewer = napari.Viewer()
    widget = MainWidget(
        viewer, simulate=simulate, noise=noise, phantom=phantom
    )
    viewer.window.add_dock_widget(widget, name="smart-spi-napari")
    napari.run()
    return viewer


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.list_phantoms:
        print("Built-in simulation targets (all bundled, nothing downloaded):")
        for name in available_phantoms():
            marker = "  (default)" if name == DEFAULT_PHANTOM else ""
            print(f"  {name}{marker}")
        print("Any path to an image file also works.")
        return 0

    if args.clear_matrix_cache:
        removed = clear_cache()
        print(f"Removed {removed} cached matrices from {cache_dir()}")
        return 0

    if args.build_matrices:
        return _run_build_matrices(args)

    if args.self_test:
        return _run_self_test(args)

    simulate = resolve_simulate(args.simulate)
    if simulate:
        os.environ["SMARTSPI_SIMULATE"] = "1"
    if args.simulate is False:
        blockers = missing_hardware_requirements()
        if blockers:
            print("WARNING: --hardware requested but this machine reports:")
            for blocker in blockers:
                print(f"  - {blocker}")

    print(f"SMART-SPI {__version__} | mode: {_describe_mode(simulate)}")

    if args.check:
        return _run_check(args, simulate)

    launch(
        simulate=simulate,
        noise=args.noise,
        safe_gl=args.safe_gl,
        phantom=args.phantom,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
