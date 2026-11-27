"""
GUI smoke tests: the acquisition widget must build, dock and run a simulated
measurement without a microscope attached.
"""

import numpy as np
import pytest

napari = pytest.importorskip("napari")

from smart_spi_napari.processors.patternGeneration import (  # noqa: E402
    CSpattern,
)
from smart_spi_napari.processors.reconstruction import (  # noqa: E402
    available_methods,
)
from smart_spi_napari.widget.main import MainWidget  # noqa: E402
from smart_spi_napari.widget.pattern import (  # noqa: E402
    PATTERN_TYPE_NAMES,
    Pattern_modes,
)
from smart_spi_napari.widget.reconstruction import (  # noqa: E402
    RECONSTRUCTION_HINTS,
    Reconstruction_modes,
)


@pytest.fixture
def widget(make_napari_viewer):
    viewer = make_napari_viewer()
    return MainWidget(viewer, simulate=True)


def test_widget_builds_in_simulation(widget):
    assert widget.simulate is True
    assert [widget.tabText(i) for i in range(widget.count())] == [
        "Acquisition",
        "Patterns",
        "Measure",
        "Reconstruct",
    ]


def test_widget_can_shrink_so_the_canvas_survives(widget):
    """
    Regression: the tabs used to demand ~500x720 px, which napari's dock
    honours, squeezing the image canvas to zero width on a normal window.
    Both tabs are in scroll areas now, so the dock can be made small.
    """
    minimum = widget.minimumSizeHint()
    assert minimum.width() < 300
    assert minimum.height() < 400


def test_widget_docks(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = MainWidget(viewer, simulate=True)
    dock = viewer.window.add_dock_widget(widget, name="smart-spi-napari")
    assert dock is not None


def test_widget_is_reachable_from_the_plugins_menu(make_napari_viewer, monkeypatch):
    monkeypatch.setenv("SMARTSPI_SIMULATE", "1")
    viewer = make_napari_viewer()
    _, widget = viewer.window.add_plugin_dock_widget(
        "smart-spi-napari", "SMART-SPI Acquisition"
    )
    assert isinstance(widget, MainWidget)
    assert widget.simulate is True


def test_daq_channels_are_offered_and_wired(widget):
    assert widget.acquisition_widget.channels == ["SimDev1/ai0", "SimDev1/ai1"]
    # Seeded at construction, so a measurement works without pressing "Set".
    assert widget.h.trigger_channel == "SimDev1/ai0"
    assert widget.h.signal_channel == "SimDev1/ai1"


def test_changing_a_dmd_setting_before_loading_patterns_does_not_raise(widget):
    """Regression: this used to call setTiming() on a device with no sequence."""
    widget.pattern_widget.shape_in_dmd.val = 64
    widget.acquisition_widget.timing.val = 2.0
    assert widget.h.pattern_size_dmd == 64
    assert widget.h.sequence_time == 2.0


def test_every_pattern_mode_maps_to_a_known_cspattern_type():
    for mode in Pattern_modes:
        assert PATTERN_TYPE_NAMES[mode.value] in (
            "hadamard",
            "scrambledh",
            "bernoulli",
        )


def test_build_patterns_then_measure(widget, qtbot):
    dmd = widget.pattern_widget
    widget.acquisition_widget.initialize_dmd()
    assert widget.h.dmd_connected

    # Order index 2 -> 2**(2+2) = 16 pixels across; keep the DMD-side pattern
    # small so the test stays quick.
    dmd.pattern_order.combo.setCurrentIndex(2)
    dmd.shape_in_dmd.val = 64
    dmd.set_dmd_pattern_settings()
    dmd.set_patterns_build()

    assert widget.h.pattern_size == 16
    assert dmd.list_widget.count() == 1
    assert widget.h.dmd1.numSeqLoaded == 1

    widget.h.set_sequence()
    widget.measure()
    qtbot.waitUntil(lambda: "stack" in widget.viewer.layers, timeout=60000)

    measurement = widget.viewer.layers["stack"].data
    assert measurement.shape == (16, 16)

    widget.reconstruct()
    name = "reconstruction (backprojection)"
    qtbot.waitUntil(lambda: name in widget.viewer.layers, timeout=60000)
    assert widget.viewer.layers[name].data.shape == (16, 16)


def test_show_target_adds_the_ground_truth_layer(widget):
    widget.h.pattern_size = 16
    widget.show_target()

    layer = widget.viewer.layers[widget.measurement_widget.TARGET_LAYER_NAME]
    assert layer.data.shape == (16, 16)

    # Re-showing at a different order updates in place rather than piling up.
    widget.h.pattern_size = 32
    widget.show_target()
    assert len(widget.viewer.layers) == 1
    assert widget.viewer.layers[widget.measurement_widget.TARGET_LAYER_NAME].data.shape == (32, 32)


def test_show_target_keeps_the_users_layer_selected(widget):
    measurement = widget.viewer.add_image(np.zeros((4, 4)), name="stack")
    widget.viewer.layers.selection.active = measurement

    widget.show_target()

    assert widget.viewer.layers.selection.active is measurement
    assert widget._layer is measurement


def test_custom_phantom_reaches_the_simulated_daq(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = MainWidget(viewer, simulate=True, phantom="shepp-logan")
    assert widget.h.daq.phantom == "shepp-logan"
    assert "shepp-logan" in widget.acquisition_widget._mode_text()


def test_dropdown_offers_every_method_in_the_same_order(widget):
    combo = widget.reconstruction_widget.method.combo
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels == [m.name for m in Reconstruction_modes]
    assert len(labels) == len(available_methods())


@pytest.mark.parametrize("mode", list(Reconstruction_modes))
def test_selecting_a_method_reaches_the_processor(widget, mode):
    rw = widget.reconstruction_widget
    rw.method.combo.setCurrentIndex(mode.value)

    expected = available_methods()[mode.value]
    assert rw.selected_method() == expected
    assert widget.h.reconstruction_method == expected
    assert rw.hint.text() == RECONSTRUCTION_HINTS[expected]


@pytest.mark.parametrize(
    ("mode", "enabled"),
    [
        (Reconstruction_modes.Backprojection, set()),
        (Reconstruction_modes.Ridge, {"ridge_alpha"}),
        (Reconstruction_modes.TV, {"tv_weight", "tv_iterations"}),
        (Reconstruction_modes.DPIR, {"dpir_noise"}),
        (Reconstruction_modes.DPS, {"dps_guidance", "diffusion_samples"}),
        (Reconstruction_modes.DDS, {"diffusion_samples"}),
    ],
)
def test_only_the_relevant_parameters_are_enabled(widget, mode, enabled):
    rw = widget.reconstruction_widget
    rw.method.combo.setCurrentIndex(mode.value)

    names = rw._SPINBOXES
    active = {n for n in names if getattr(rw, n).sbox.isEnabled()}
    assert active == enabled


def test_parameter_edits_reach_the_processor(widget):
    rw = widget.reconstruction_widget
    rw.method.combo.setCurrentIndex(Reconstruction_modes.TV.value)
    rw.tv_weight.val = 0.075
    rw.tv_iterations.val = 25

    assert widget.h.tv_weight == pytest.approx(0.075)
    assert widget.h.tv_iterations == 25


def test_reconstructing_with_tv_names_the_layer_after_the_method(widget, qtbot):
    order = 8
    widget.h.pattern_size = order
    widget.h.p = CSpattern("hadamard", order)

    truth = widget.h.simulated_target()
    measurement = widget.h.p.Mmatrix.astype(float) @ truth.reshape(-1) / order**2
    widget.viewer.add_image(measurement.reshape(order, order), name="stack")

    widget.reconstruction_widget.method.combo.setCurrentIndex(
        Reconstruction_modes.TV.value
    )
    widget.reconstruct()
    qtbot.waitUntil(
        lambda: "reconstruction (tv)" in widget.viewer.layers, timeout=60000
    )
    assert widget.viewer.layers["reconstruction (tv)"].data.shape == (order, order)


def test_repeated_reconstructions_stack_as_numbered_layers(widget, qtbot):
    order = 8
    widget.h.pattern_size = order
    widget.h.p = CSpattern("hadamard", order)

    truth = widget.h.simulated_target()
    measurement = widget.h.p.Mmatrix.astype(float) @ truth.reshape(-1) / order**2
    widget.viewer.add_image(measurement.reshape(order, order), name="stack")

    widget.reconstruction_widget.method.combo.setCurrentIndex(
        Reconstruction_modes.Backprojection.value
    )
    widget.viewer.layers.selection.active = widget.viewer.layers["stack"]
    for name in ("reconstruction (backprojection)",
                 "reconstruction (backprojection) #2",
                 "reconstruction (backprojection) #3"):
        # No reselecting: the measurement stays selected after each run
        widget.reconstruct()
        qtbot.waitUntil(lambda: name in widget.viewer.layers, timeout=60000)
        assert widget.viewer.layers.selection.active.name == "stack"


def test_a_failing_method_reports_instead_of_crashing(
    widget, qtbot, monkeypatch, tmp_path
):
    """A method that raises (here: DPS without its weights) is reported."""
    pytest.importorskip("torch")
    reported = []
    monkeypatch.setattr(
        widget.reconstruction_widget, "_report", reported.append
    )
    missing = tmp_path / "no_such_checkpoint.pt"
    monkeypatch.setenv("SMARTSPI_DIFFUSION_PATH", str(missing))

    # 4x4 measurement against a matching order-4 pattern set, so the failure
    # under test is the missing weights rather than a size mismatch.
    widget.h.pattern_size = 4
    widget.h.p = CSpattern("hadamard", 4)
    widget.viewer.add_image(np.zeros((4, 4)), name="stack")
    widget.reconstruction_widget.method.combo.setCurrentIndex(
        Reconstruction_modes.DPS.value
    )
    widget.reconstruct()

    qtbot.waitUntil(lambda: bool(reported), timeout=30000)
    assert isinstance(reported[0], FileNotFoundError)
    assert str(missing) in str(reported[0])


def test_save_measurement_writes_a_mat_file(widget, tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    widget.viewer.add_image(np.arange(16.0).reshape(4, 4), name="stack")
    widget.measurement_widget.folder_chooser.value = tmp_path

    widget.save_measurement()

    saved = tmp_path / "stack.mat"
    assert saved.exists()
    assert scipy_io.loadmat(str(saved))["a"].size == 16
