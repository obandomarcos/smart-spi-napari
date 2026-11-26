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
LEARNED = ("dpir", "dps", "dds")

# Learned methods: small, seeded runs so the suite stays fast. The diffusion
# methods use the bundled MNIST prior (32x32, resampled to ORDER).
LEARNED_PARAMS = {
    "dpir": {},
    "dps": {"prior": "mnist", "num_steps": 50, "n_samples": 2},
    "dds": {"prior": "mnist", "num_steps": 50, "n_samples": 2},
}


def _weights_present(method):
    from smart_spi_napari.processors.reconstruction import (
        _WEIGHTS_DIR,
        DIFFUSION_PRIORS,
    )
    import os

    name = "drunet_gray.pth" if method == "dpir" else DIFFUSION_PRIORS["mnist"][0]
    return os.path.exists(os.path.join(_WEIGHTS_DIR, name))


def run_learned(matrix, y, shape, method):
    torch = pytest.importorskip("torch")
    if not _weights_present(method):
        pytest.skip(f"{method} weights are not bundled in this checkout")
    torch.manual_seed(0)
    return reconstruct(matrix, y, shape, method, **LEARNED_PARAMS[method])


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


@pytest.mark.parametrize("method", LEARNED)
def test_learned_methods_return_a_comparable_image(problem, method):
    """Right shape, finite, and on the same brightness scale as the others."""
    matrix, truth = problem
    image = run_learned(matrix, measure(matrix, truth), truth.shape, method)
    assert image.shape == truth.shape
    assert np.isfinite(image).all()
    assert 0.5 < image.max() / truth.max() < 1.5


def test_dpir_matches_noise_free_hadamard_data(problem):
    """With a full orthogonal set the data pins the image; DPIR must keep it."""
    matrix, truth = problem
    image = run_learned(matrix, measure(matrix, truth), truth.shape, "dpir")
    assert rmse(image, truth) < 0.03  # measured ~0.010


def test_dpir_beats_backprojection_on_noisy_data(problem):
    matrix, truth = problem
    y = measure(matrix, truth, noise=0.004, seed=1)
    base = reconstruct(matrix, y, truth.shape, "backprojection")
    denoised = run_learned(matrix, y, truth.shape, "dpir")
    assert rmse(denoised, truth) < rmse(base, truth)  # ~0.053 vs ~0.059


def test_dps_follows_full_hadamard_data(problem):
    """
    Regression test: DPS used to compare raw-unit measurements against a
    [0, 1] image with unnormalised patterns, so its gradient was clipped to
    a sign and the sample ignored the data (correlation ~0.1 with the truth).
    """
    matrix, truth = problem
    image = run_learned(matrix, measure(matrix, truth), truth.shape, "dps")
    correlation = np.corrcoef(image.ravel(), truth.ravel())[0, 1]
    assert correlation > 0.95  # measured ~0.999


def test_dds_is_consistent_with_full_hadamard_data(problem):
    """DDS projects onto the measurements; a full set leaves one solution."""
    matrix, truth = problem
    image = run_learned(matrix, measure(matrix, truth), truth.shape, "dds")
    assert rmse(image, truth) < 0.01  # measured ~0.001


def test_diffusion_prior_resolution_need_not_match(problem):
    """The 32x32 MNIST prior reconstructs a 16x16 image (Tweedie resampled)."""
    matrix, truth = problem
    assert truth.shape != (32, 32)
    image = run_learned(matrix, measure(matrix, truth), truth.shape, "dds")
    assert image.shape == truth.shape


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
