"""
Tests for reconstructing measurements recorded elsewhere: loading a
measurement, a pattern matrix and a ground-truth image from files.

No Qt needed: this exercises processors/user_data.py and the processor hooks
the Measure tab's "Your own data" buttons call.
"""

import numpy as np
import pytest
import scipy.io

from smart_spi_napari.hardware import load_phantom
from smart_spi_napari.processors.AcquisitionProcessor import AcquisitionProcessor
from smart_spi_napari.processors.user_data import (
    ground_truth_source,
    load_ground_truth,
    load_measurement,
    load_pattern_matrix,
    measurement_image,
)

ORDER = 8


@pytest.fixture
def own_experiment():
    """A random (non-Hadamard) pattern set and the data it would measure."""
    rng = np.random.default_rng(7)
    matrix = rng.integers(0, 2, size=(ORDER**2, ORDER**2)).astype(float)
    truth = load_phantom("camera", ORDER)
    y = matrix @ truth.reshape(-1)
    return matrix, truth, y


def _write(path, array, name):
    suffix = path.suffix
    if suffix == ".npy":
        np.save(path, array)
    elif suffix == ".npz":
        np.savez(path, **{name: array})
    elif suffix == ".mat":
        scipy.io.savemat(path, {name: array, "label": "from the lab"})
    elif suffix == ".csv":
        np.savetxt(path, np.atleast_2d(array), delimiter=",")
    elif suffix == ".txt":
        np.savetxt(path, np.atleast_2d(array))
    return path


@pytest.mark.parametrize("suffix", [".npy", ".npz", ".mat", ".csv", ".txt"])
def test_measurement_round_trips_through_every_format(tmp_path, own_experiment, suffix):
    _, _, y = own_experiment
    path = _write(tmp_path / f"y{suffix}", y, "y")
    assert np.allclose(load_measurement(path), y)


def test_measurement_saved_by_the_plugin_loads_back(tmp_path, own_experiment):
    """Save measurement writes {'a': flat values, 'label': name}."""
    _, _, y = own_experiment
    path = tmp_path / "stack.mat"
    scipy.io.savemat(path, {"a": y.reshape(ORDER, ORDER).flatten(), "label": "stack"})
    assert np.allclose(load_measurement(path), y)


def test_ambiguous_files_name_their_variables(tmp_path):
    path = tmp_path / "many.mat"
    scipy.io.savemat(path, {"first": np.ones(4), "second": np.zeros(4)})
    with pytest.raises(KeyError, match="first.*second"):
        load_measurement(path)
    assert np.allclose(load_measurement(path, key="second"), 0)


@pytest.mark.parametrize("layout", ["rows", "stack"])
def test_pattern_matrix_layouts(tmp_path, own_experiment, layout):
    matrix, _, _ = own_experiment
    data = matrix if layout == "rows" else matrix.reshape(-1, ORDER, ORDER)
    path = _write(tmp_path / "M.npy", data, "M")
    assert np.array_equal(load_pattern_matrix(path), matrix)


def test_a_transposed_matrix_is_reported_as_such(tmp_path):
    # 64 patterns of 8x8 is fine; 50 patterns stored as columns is not
    path = _write(tmp_path / "M.npy", np.ones((64, 50)), "M")
    with pytest.raises(ValueError, match="transposed"):
        load_pattern_matrix(path)


def test_measurement_image_is_square_only_when_it_can_be():
    assert measurement_image(np.arange(16)).shape == (4, 4)
    assert measurement_image(np.arange(10)).shape == (1, 10)
    # either way the values come back in pattern order
    assert np.array_equal(measurement_image(np.arange(10)).reshape(-1), np.arange(10))


def test_own_matrix_and_measurement_reconstruct_the_object(tmp_path, own_experiment):
    """The whole 'Your own data' path, on a non-orthogonal pattern set."""
    matrix, truth, y = own_experiment
    m_path = _write(tmp_path / "patterns.mat", matrix, "M")
    y_path = _write(tmp_path / "signal.csv", y, "y")

    processor = AcquisitionProcessor(simulate=True)
    processor.use_pattern_matrix(load_pattern_matrix(m_path))
    assert processor.pattern_size == ORDER

    image = processor.reconstruct(load_measurement(y_path), method="backprojection")
    # pseudo-inverse, up to the L = ||M||^2 scale every method shares
    factor = (image * truth).sum() / (image * image).sum()
    assert np.allclose(image * factor, truth, atol=1e-6)


def test_measurement_and_matrix_must_agree(own_experiment):
    matrix, _, y = own_experiment
    processor = AcquisitionProcessor(simulate=True)
    processor.use_pattern_matrix(matrix)
    with pytest.raises(ValueError, match="load its pattern matrix"):
        processor.reconstruct(y[:-1])


@pytest.mark.parametrize("suffix", [".png", ".npy", ".mat"])
def test_ground_truth_from_image_or_array(tmp_path, suffix):
    rng = np.random.default_rng(0)
    image = rng.random((20, 20))
    if suffix == ".png":
        from PIL import Image

        path = tmp_path / "truth.png"
        Image.fromarray((image * 255).astype(np.uint8)).save(path)
    else:
        path = _write(tmp_path / f"truth{suffix}", image, "x")

    gt = load_ground_truth(path, ORDER)
    assert gt.shape == (ORDER, ORDER)
    assert gt.min() >= 0 and gt.max() <= 1


def test_ground_truth_becomes_the_simulated_object(tmp_path):
    image = np.zeros((ORDER, ORDER))
    image[2:6, 3:5] = 1.0
    path = _write(tmp_path / "bar.npy", image, "x")

    processor = AcquisitionProcessor(simulate=True)
    processor.pattern_size = ORDER
    assert processor.use_ground_truth(ground_truth_source(path))
    assert np.allclose(processor.simulated_target(), image)


def test_ground_truth_is_only_a_reference_on_hardware(tmp_path):
    processor = AcquisitionProcessor.__new__(AcquisitionProcessor)
    processor.simulate = False
    assert processor.use_ground_truth("anything.png") is False


# -- colour images -------------------------------------------------------------

def _colour_scene():
    """Red left half, blue right half: equal value, very different luminance."""
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, :8, 0] = 255
    rgb[:, 8:, 2] = 255
    return rgb


def _check_luminance(gt):
    # BT.709: red is brighter than blue, so after min-max scaling the left
    # half is 1 and the right half 0 -- not two equal grays.
    assert gt.shape == (ORDER, ORDER)
    assert np.allclose(gt[:, : ORDER // 2 - 1], 1.0, atol=1e-6)
    assert np.allclose(gt[:, ORDER // 2 + 1 :], 0.0, atol=1e-6)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "P", "LA"])
def test_colour_image_files_become_grayscale(tmp_path, mode):
    from PIL import Image

    img = Image.fromarray(_colour_scene(), "RGB")
    if mode == "LA":
        img = img.convert("L").convert("LA")
    elif mode != "RGB":
        img = img.convert(mode)
    path = tmp_path / f"scene_{mode}.png"
    img.save(path)

    _check_luminance(load_ground_truth(path, ORDER))


@pytest.mark.parametrize("layout", ["channels_last", "channels_first", "rgba"])
def test_colour_arrays_become_grayscale(tmp_path, layout):
    rgb = _colour_scene().astype(float) / 255
    if layout == "channels_first":
        rgb = np.moveaxis(rgb, -1, 0)
    elif layout == "rgba":
        rgb = np.concatenate([rgb, np.ones((16, 16, 1))], axis=-1)
    path = _write(tmp_path / "scene.npy", rgb, "x")
    _check_luminance(load_ground_truth(path, ORDER))


def test_an_image_stack_is_refused_not_misread(tmp_path):
    path = _write(tmp_path / "stack.npy", np.random.default_rng(0).random((7, 16, 16)), "x")
    with pytest.raises(ValueError, match="stack"):
        load_ground_truth(path, ORDER)
