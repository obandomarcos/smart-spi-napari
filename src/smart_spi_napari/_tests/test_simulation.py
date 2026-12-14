"""
Tests for the simulated acquisition path.

None of these need napari, Qt or a microscope: they drive the processor
directly, so they run anywhere and stay fast.
"""

import platform

import numpy as np
import pytest

from smart_spi_napari.hardware import (
    DEFAULT_PHANTOM,
    SimulatedDAQ,
    SimulatedDMD,
    available_phantoms,
    default_phantom,
    load_phantom,
    resolve_simulate,
)
from smart_spi_napari.launch import build_parser, main, self_test
from smart_spi_napari.processors.AcquisitionProcessor import AcquisitionProcessor

ORDER = 8


def make_processor(**kwargs):
    processor = AcquisitionProcessor(simulate=True, **kwargs)
    processor.pattern_size = ORDER
    processor.number_of_patterns = ORDER**2
    processor.pattern_size_dmd = 4 * ORDER
    return processor


def test_simulate_is_selected_by_env(monkeypatch):
    monkeypatch.setenv("SMARTSPI_SIMULATE", "1")
    assert resolve_simulate(None) is True
    monkeypatch.setenv("SMARTSPI_SIMULATE", "0")
    # Falls back to hardware auto-detection, which is False off the microscope
    # PC; either way an explicit request must win.
    assert resolve_simulate(True) is True
    assert resolve_simulate(False) is False


def test_processor_uses_simulated_backends():
    processor = make_processor()
    assert isinstance(processor.dmd1, SimulatedDMD)
    assert isinstance(processor.daq, SimulatedDAQ)
    assert processor.list_daq_channels() == ["SimDev1/ai0", "SimDev1/ai1"]


def test_build_sequence_requires_an_initialized_dmd():
    processor = make_processor()
    with pytest.raises(RuntimeError, match="not initialized"):
        processor.build_sequence()


def test_acquire_produces_one_trigger_pulse_per_pattern():
    processor = make_processor()
    processor.init_dmd()
    processor.build_sequence()
    processor.load_current_sequence()
    processor.set_sequence()

    raw = processor.acquire()
    assert raw.shape[0] == 2

    trigger = raw[0]
    rising = np.count_nonzero(np.diff(trigger) == 1)
    falling = np.count_nonzero(np.diff(trigger) == -1)
    assert rising == falling == ORDER**2


def normalize(a):
    return a / np.abs(a).max()


@pytest.mark.parametrize("phantom", ["camera", "shepp-logan", "blobs", None])
def test_reconstruction_recovers_the_target_image(phantom):
    """Hadamard sensing is exact, whatever the object is."""
    image = self_test(simulate=True, order=ORDER, phantom=phantom)
    assert image.shape == (ORDER, ORDER)

    expected = load_phantom(phantom, ORDER)
    assert np.allclose(normalize(image), normalize(expected), atol=1e-6)


def test_default_target_is_a_real_image_not_the_analytic_blobs():
    assert DEFAULT_PHANTOM in available_phantoms()
    assert DEFAULT_PHANTOM != "blobs"
    real = load_phantom(None, ORDER)
    assert not np.allclose(real, default_phantom(ORDER))


def test_noise_degrades_but_does_not_break_reconstruction():
    image = self_test(simulate=True, order=ORDER, noise=0.01)
    expected = load_phantom(None, ORDER)
    assert np.abs(normalize(image) - normalize(expected)).max() < 0.5


@pytest.mark.parametrize("pattern_type", ["hadamard", "scrambledh", "bernoulli"])
def test_every_gui_pattern_type_builds_and_acquires(pattern_type):
    processor = make_processor()
    processor.sequence_type = pattern_type
    processor.init_dmd()
    processor.build_sequence()
    processor.load_current_sequence()
    processor.set_sequence()

    raw = processor.acquire()
    measurement = processor.chopper(raw[1, :], raw[0, :], processor.drop_samples)
    assert measurement.shape == (ORDER, ORDER)
    assert processor.reconstruct(measurement.flatten()).shape == (ORDER, ORDER)


def test_chopper_returns_a_row_for_a_non_square_pulse_count():
    """A subsampled sequence: fewer pulses than pixels, not a square number."""
    processor = make_processor()
    trigger = np.array([0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0], dtype=float)
    signal = np.arange(trigger.size, dtype=float)
    measurement = processor.chopper(signal, trigger, 1)
    assert measurement.shape == (1, 3)


def test_chopper_subtracts_pairs_of_a_differential_sequence():
    processor = make_processor()
    processor.differential = True
    trigger = np.array([0, 1, 1, 0] * 4 + [0], dtype=float)
    signal = np.repeat([0.0, 5.0, 2.0, 1.0], 4)
    signal = np.append(signal, 0.0)
    assert np.allclose(processor.chopper(signal, trigger, 0).ravel(), [-5.0, 1.0])
    with pytest.raises(ValueError, match="even number"):
        processor.chopper(signal[:-4], trigger[:-4], 0)


def test_reconstruct_rejects_a_mismatched_measurement():
    processor = make_processor()
    with pytest.raises(ValueError, match="Rebuild the pattern set"):
        processor.reconstruct(np.zeros(7))


def test_dmd_refuses_to_project_without_a_sequence():
    dmd = SimulatedDMD()
    dmd.initDMD()
    with pytest.raises(ValueError, match="No sequence loaded"):
        dmd.startSequence()


@pytest.mark.parametrize("name", available_phantoms())
@pytest.mark.parametrize("size", [4, 16])
def test_every_named_phantom_loads_at_any_order(name, size):
    image = load_phantom(name, size)
    assert image.shape == (size, size)
    assert image.dtype.kind == "f"
    assert 0.0 <= image.min() and image.max() <= 1.0


def test_phantom_accepts_a_file_path(tmp_path):
    imageio = pytest.importorskip("skimage.io")
    path = tmp_path / "target.png"
    imageio.imsave(str(path), (np.eye(8) * 255).astype(np.uint8))

    image = load_phantom(str(path), 8)
    assert image.shape == (8, 8)
    # A diagonal stays brighter on the diagonal than off it.
    assert image.diagonal().mean() > image.mean()


def test_phantom_accepts_an_array():
    source = np.linspace(0, 1, 64).reshape(8, 8)
    assert load_phantom(source, 8).shape == (8, 8)
    assert load_phantom(source, 4).shape == (4, 4)


def test_rgb_phantom_is_reduced_to_grayscale():
    assert load_phantom("astronaut", 8).ndim == 2


def test_unknown_phantom_name_is_reported():
    with pytest.raises(FileNotFoundError, match="not a known sample name"):
        load_phantom("definitely-not-a-phantom", 8)


def test_changing_pattern_order_resamples_the_same_target():
    """The DAQ must follow the order the GUI selects, not a fixed array."""
    daq = SimulatedDAQ(phantom="camera")
    assert daq.target(8).shape == (8, 8)
    assert daq.target(32).shape == (32, 32)


@pytest.mark.skipif(
    platform.system() == "Windows",
    reason="the real driver may genuinely import on the microscope PC",
)
def test_hardware_mode_explains_itself_instead_of_crashing():
    with pytest.raises(RuntimeError, match="--simulate"):
        AcquisitionProcessor(simulate=False)


def test_cli_self_test_exits_zero(capsys):
    assert main(["--self-test"]) == 0
    assert "OK" in capsys.readouterr().out


def test_cli_parses_the_mode_flags():
    parser = build_parser()
    assert parser.parse_args([]).simulate is None
    assert parser.parse_args(["--simulate"]).simulate is True
    assert parser.parse_args(["--hardware"]).simulate is False


def test_sequency_order_starts_at_dc_and_grows():
    from smart_spi_napari.processors.patternGeneration import (
        CSpattern,
        sequency_order,
    )

    side = 8
    M = CSpattern("hadamard", side).Mmatrix
    order = sequency_order(M, side)
    assert sorted(order) == list(range(side * side))
    P = np.sign(M[order].astype(float)).reshape(-1, side, side)
    seq = (P[:, 0, 1:] != P[:, 0, :-1]).sum(1) + (P[:, 1:, 0] != P[:, :-1, 0]).sum(1)
    assert seq[0] == 0 and (np.diff(seq) >= 0).all()


@pytest.mark.parametrize("pattern_type", ["hadamard", "scrambledh", "bernoulli"])
@pytest.mark.parametrize("ratio", [0.25, 0.5])
def test_sampling_ratio_projects_s_patterns(pattern_type, ratio):
    processor = make_processor()
    processor.sequence_type = pattern_type
    processor.sampling_ratio = ratio
    processor.init_dmd()
    processor.build_sequence()
    processor.load_current_sequence()
    processor.set_sequence()

    s = int(round(ratio * ORDER**2))
    assert processor.number_of_patterns == s
    assert processor.p.Mmatrix.shape == (s, ORDER**2)
    raw = processor.acquire()
    measurement = processor.chopper(raw[1, :], raw[0, :], processor.drop_samples)
    assert measurement.size == s
    image = processor.reconstruct(measurement, method="ridge")
    assert image.shape == (ORDER, ORDER)


def test_sampling_ratio_out_of_range_is_rejected():
    processor = make_processor()
    processor.sampling_ratio = 0.0
    with pytest.raises(ValueError, match="s/N"):
        processor.sampled_count(ORDER)
