"""
Tests for the pattern-stack pipeline that "Build and load patterns" runs.

resample() and RotateStack() have vectorised fast paths. They are optimisations
only: every test here pins them against the original per-pattern PIL loops, so
the DMD receives exactly the same bytes as before.
"""

import numpy as np
import PIL.Image
import pytest

from smart_spi_napari.processors.patternGeneration import CSpattern

BOX = PIL.Image.Resampling.BOX


def legacy_resample(stack, npatt, dim):
    """resample() before it was vectorised."""
    out = np.zeros((dim[0], dim[1], npatt))
    for i in range(npatt):
        image = PIL.Image.fromarray(stack[:, :, i])
        out[:, :, i] = np.array(image.resize((dim[0], dim[1]), resample=BOX))
    return out


def legacy_rotate(stack, angle):
    """RotateStack() before it grew a zero-angle shortcut."""
    out = None
    for i in range(stack.shape[2]):
        rotated = PIL.Image.fromarray(stack[:, :, i]).rotate(angle, expand=True)
        if out is None:
            shape = np.array(rotated).shape
            out = np.zeros((shape[0], shape[1], stack.shape[2]), np.uint8)
        out[:, :, i] = np.array(rotated)
    return out


@pytest.mark.parametrize("kind", ["hadamard", "scrambledh", "bernoulli"])
@pytest.mark.parametrize("size", [64, 350])
def test_upscaling_matches_the_pil_loop(kind, size):
    pattern = CSpattern(kind, 8)
    expected = legacy_resample(pattern.stack, pattern.Npatt, [size, size])

    pattern.resample([size, size])
    assert np.array_equal(pattern.stack.astype(float), expected)


def test_downscaling_still_averages_via_pil():
    """BOX genuinely averages when shrinking, so the loop must be kept."""
    pattern = CSpattern("hadamard", 16)
    source = pattern.stack.copy()
    expected = legacy_resample(source, pattern.Npatt, [4, 4])

    pattern.resample([4, 4])
    assert np.array_equal(pattern.stack.astype(float), expected)
    # Averaging produces values the nearest-neighbour path could not.
    assert len(np.unique(expected)) > 2


@pytest.mark.parametrize("angle", [0, 360, -360])
def test_zero_rotation_matches_the_pil_loop(angle):
    pattern = CSpattern("hadamard", 8)
    pattern.resample([32, 32])
    expected = legacy_rotate(pattern.stack, angle)

    pattern.RotateStack(angle)
    assert pattern.stack.dtype == np.uint8
    assert np.array_equal(pattern.stack, expected)


@pytest.mark.parametrize("angle", [30, 90])
def test_real_rotation_is_untouched(angle):
    pattern = CSpattern("hadamard", 8)
    pattern.resample([32, 32])
    expected = legacy_rotate(pattern.stack, angle)

    pattern.RotateStack(angle)
    assert np.array_equal(pattern.stack, expected)


@pytest.mark.parametrize(
    ("kind", "order", "dmd", "rotation"),
    [
        ("hadamard", 8, 350, 0),
        ("hadamard", 16, 128, 0),
        ("scrambledh", 8, 350, 0),
        ("bernoulli", 8, 350, 30),
    ],
)
def test_whole_stack_is_byte_identical_to_the_old_pipeline(
    kind, order, dmd, rotation
):
    """What ultimately reaches the DMD must not have changed at all."""

    def run(legacy):
        pattern = CSpattern(kind, order)
        if legacy:
            pattern.stack = legacy_resample(
                pattern.stack, pattern.Npatt, [dmd, dmd]
            )
            pattern.dim = [dmd, dmd]
            pattern.stack = legacy_rotate(pattern.stack, rotation)
        else:
            pattern.resample([dmd, dmd])
            pattern.RotateStack(rotation)
        corner = [
            int(512 - pattern.stack.shape[0] / 2),
            int(384 - pattern.stack.shape[1] / 2),
        ]
        pattern.padToFitDim3([1024, 768], corner)
        pattern.PermuteStack()
        return pattern.stack

    assert np.array_equal(run(True), run(False))


def test_build_sequence_end_to_end_still_loads(tmp_path, monkeypatch):
    """The processor path the GUI button drives."""
    monkeypatch.setenv("SMARTSPI_CACHE_DIR", str(tmp_path))
    from smart_spi_napari.processors.AcquisitionProcessor import (
        AcquisitionProcessor,
    )

    processor = AcquisitionProcessor(simulate=True)
    processor.pattern_size = 8
    processor.number_of_patterns = 64
    processor.pattern_size_dmd = 64
    processor.rotation_pattern = 0
    processor.init_dmd()

    processor.build_sequence()
    processor.load_current_sequence()

    assert processor.dmd1.numSeqLoaded == 1
    assert processor.dmd1.n_patterns == 64
