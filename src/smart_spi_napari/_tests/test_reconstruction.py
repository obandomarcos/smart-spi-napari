"""
Tests for the reconstruction methods.

These run on synthetic measurements built straight from a pattern matrix, so
they need neither Qt nor a microscope.
"""

import numpy as np
import pytest

from smart_spi_napari.hardware import load_phantom
from smart_spi_napari.processors.patternGeneration import CSpattern
from smart_spi_napari.processors.reconstruction import (
    available_methods,
    reconstruct,
)

ORDER = 16
IMPLEMENTED = ("backprojection", "ridge", "tv")
PLACEHOLDERS = ("dpir", "dps", "dds")


@pytest.fixture(scope="module")
def problem():
    """(matrix, truth) for a full Hadamard design."""
    matrix = CSpattern("hadamard", ORDER).Mmatrix.astype(float)
    truth = load_phantom("camera", ORDER)
    return matrix, truth


def measure(matrix, truth, noise=0.0, seed=0):
    """Noise-free or noisy single-pixel data, matching what SimulatedDAQ makes."""
    y = matrix @ truth.reshape(-1) / matrix.shape[1]
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise, size=y.shape)
    return y


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def test_menu_lists_every_method_in_order():
    assert available_methods() == [
        "backprojection",
        "ridge",
        "tv",
        "dpir",
        "dps",
        "dds",
    ]


@pytest.mark.parametrize("method", IMPLEMENTED)
def test_implemented_methods_return_the_right_shape(problem, method):
    matrix, truth = problem
    image = reconstruct(matrix, measure(matrix, truth), truth.shape, method)
    assert image.shape == truth.shape
    assert np.isfinite(image).all()


@pytest.mark.parametrize("method", PLACEHOLDERS)
def test_placeholder_methods_say_so_instead_of_returning_junk(problem, method):
    matrix, truth = problem
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        reconstruct(matrix, measure(matrix, truth), truth.shape, method)


def test_unknown_method_is_rejected(problem):
    matrix, truth = problem
    with pytest.raises(ValueError, match="Unknown reconstruction method"):
        reconstruct(matrix, measure(matrix, truth), truth.shape, "wavelet")


def test_backprojection_is_exact_without_noise(problem):
    matrix, truth = problem
    image = reconstruct(matrix, measure(matrix, truth), truth.shape)
    assert rmse(image, truth) < 1e-9


@pytest.mark.parametrize("method", IMPLEMENTED)
def test_every_method_returns_a_comparable_scale(problem, method):
    """Switching method must change the image, not its brightness."""
    matrix, truth = problem
    image = reconstruct(matrix, measure(matrix, truth), truth.shape, method)
    assert 0.5 < image.max() / truth.max() < 1.5


def test_ridge_alpha_shrinks_towards_zero(problem):
    """On an orthogonal design ridge is backprojection scaled by 1/(1+alpha)."""
    matrix, truth = problem
    y = measure(matrix, truth)
    base = reconstruct(matrix, y, truth.shape, "backprojection")
    weak = reconstruct(matrix, y, truth.shape, "ridge", alpha=0.01)
    strong = reconstruct(matrix, y, truth.shape, "ridge", alpha=1.0)

    assert strong.max() < weak.max() < base.max()
    assert np.allclose(strong, base / 2.0, atol=1e-6)


def test_ridge_beats_backprojection_on_a_non_orthogonal_design():
    """Where ridge actually earns its place: correlated patterns."""
    matrix = CSpattern("bernoulli", ORDER).Mmatrix.astype(float)
    truth = load_phantom("camera", ORDER)
    y = measure(matrix, truth, noise=0.004, seed=3)

    def scaled_rmse(image):
        # These designs recover the object up to a global factor.
        factor = (image * truth).sum() / (image * image).sum()
        return rmse(image * factor, truth)

    base = reconstruct(matrix, y, truth.shape, "backprojection")
    regularised = reconstruct(matrix, y, truth.shape, "ridge", alpha=0.05)
    assert scaled_rmse(regularised) < scaled_rmse(base)


def test_tv_beats_backprojection_on_noisy_data(problem):
    matrix, truth = problem
    y = measure(matrix, truth, noise=0.004, seed=1)

    base = reconstruct(matrix, y, truth.shape, "backprojection")
    denoised = reconstruct(
        matrix, y, truth.shape, "tv", weight=0.02, iterations=40
    )
    assert rmse(denoised, truth) < rmse(base, truth)


def test_tv_weight_controls_smoothness(problem):
    """More weight -> less total variation left in the result."""
    matrix, truth = problem
    y = measure(matrix, truth, noise=0.004, seed=1)

    def total_variation(image):
        return float(
            np.abs(np.diff(image, axis=0)).sum()
            + np.abs(np.diff(image, axis=1)).sum()
        )

    light = reconstruct(matrix, y, truth.shape, "tv", weight=0.005, iterations=30)
    heavy = reconstruct(matrix, y, truth.shape, "tv", weight=0.1, iterations=30)
    assert total_variation(heavy) < total_variation(light)


def test_reconstruct_rejects_a_length_mismatch(problem):
    matrix, truth = problem
    with pytest.raises(ValueError, match="rows"):
        reconstruct(matrix, np.zeros(7), truth.shape)


def test_unused_parameters_are_ignored(problem):
    """The GUI passes every parameter it holds, whatever the method."""
    matrix, truth = problem
    image = reconstruct(
        matrix,
        measure(matrix, truth),
        truth.shape,
        "backprojection",
        alpha=0.1,
        weight=0.3,
        iterations=5,
    )
    assert image.shape == truth.shape
