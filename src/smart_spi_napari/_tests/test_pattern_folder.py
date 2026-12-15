"""
Tests for 'Load sequence from folder': reading pattern images in the right
order, as {0, 1}, recognising +/- pairs and upsampled storage, and the whole
simulated acquisition with such a folder.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smart_spi_napari.hardware import load_phantom
from smart_spi_napari.processors.AcquisitionProcessor import AcquisitionProcessor
from smart_spi_napari.processors.pattern_folder import (
    find_pattern_files,
    read_pattern_folder,
)
from smart_spi_napari.processors.patternGeneration import CSpattern

ORDER = 8
UPSAMPLE = 4  # stored at 32x32, like the bundled 8x8 sets stored at 128x128

BUNDLED = Path(__file__).resolve().parents[1] / "patterns"


def hadamard_pairs(order=ORDER, upsample=UPSAMPLE, mask=None):
    """Positive/negative frames of a Hadamard set, as {0, 1} images."""
    H = CSpattern("hadamard", order).Mmatrix.reshape(-1, order, order)
    positive = (H > 0).astype(np.uint8)
    frames = []
    for pos in positive:
        for frame in (pos, 1 - pos):
            big = np.kron(frame, np.ones((upsample, upsample), np.uint8))
            frames.append(big if mask is None else big * mask)
    return np.stack(frames), H.reshape(order**2, -1).astype(float)


def write_folder(folder, frames, scale=1, name="img_{:05d}.bmp"):
    folder.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(frames):
        Image.fromarray((frame * scale).astype(np.uint8), "L").save(
            folder / name.format(k)
        )
    return folder


def test_files_come_in_numeric_order_and_junk_is_ignored(tmp_path):
    frames, _ = hadamard_pairs()
    write_folder(tmp_path, frames[:12], name="pattern_{}.png")  # no zero padding
    (tmp_path / "notes.txt").write_text("acquired 2026-11-20")
    (tmp_path / "pattern_0.png:Zone.Identifier").write_text("[ZoneTransfer]")
    (tmp_path / ".DS_Store").write_bytes(b"\0")

    names = [p.name for p in find_pattern_files(tmp_path)]
    assert names == [f"pattern_{k}.png" for k in range(12)]


def test_a_single_subfolder_is_descended_into(tmp_path):
    frames, _ = hadamard_pairs()
    write_folder(tmp_path / "base8_32x32", frames)
    assert len(find_pattern_files(tmp_path)) == frames.shape[0]


@pytest.mark.parametrize("scale", [1, 255])
def test_differential_upsampled_set(tmp_path, scale):
    """Like base08_128x128_S: 0/1 (or 0/255) images, +/- pairs, block-upsampled."""
    frames, H = hadamard_pairs()
    folder = read_pattern_folder(write_folder(tmp_path, frames, scale=scale))

    assert folder.differential
    assert np.array_equal(folder.projected, frames)          # exactly what is projected
    assert folder.side == ORDER                              # native, not 32x32
    assert np.array_equal(folder.matrix, H)                  # P+ - P- = Hadamard rows


def test_differential_set_inside_a_disc(tmp_path):
    """Like the _C sets: pairs complementary only inside an illuminated disc."""
    side = ORDER * UPSAMPLE
    r = np.hypot(*(np.indices((side, side)) - (side - 1) / 2))
    disc = (r < side / 2 - 1).astype(np.uint8)
    frames, _ = hadamard_pairs(mask=disc)
    folder = read_pattern_folder(write_folder(tmp_path, frames))

    assert folder.differential
    assert folder.side == side  # the disc edge is not block-constant
    assert folder.matrix.shape == (ORDER**2, side**2)


def test_plain_sets_are_not_mistaken_for_pairs(tmp_path):
    H = CSpattern("hadamard", ORDER).Mmatrix.reshape(-1, ORDER, ORDER)
    folder = read_pattern_folder(write_folder(tmp_path, (H > 0).astype(np.uint8)))
    assert not folder.differential
    assert folder.matrix.shape == (ORDER**2, ORDER**2)


def test_mixed_sizes_are_refused(tmp_path):
    write_folder(tmp_path, [np.zeros((8, 8))], name="a_{}.png")
    write_folder(tmp_path, [np.zeros((16, 16))], name="b_{}.png")
    with pytest.raises(ValueError, match="same size"):
        read_pattern_folder(tmp_path)


def test_simulated_acquisition_with_a_differential_folder(tmp_path):
    """Load folder -> project all frames -> chop -> subtract pairs -> reconstruct."""
    frames, _ = hadamard_pairs()
    processor = AcquisitionProcessor(simulate=True)
    processor.init_dmd()
    processor.pattern_folder = str(write_folder(tmp_path, frames))

    processor.build_sequence(load_from_folder=True)
    processor.load_current_sequence()
    assert processor.number_of_patterns == frames.shape[0]   # every frame projected
    assert processor.differential and processor.pattern_size == ORDER

    raw = processor.acquire()
    measurement = processor.chopper(raw[1, :], raw[0, :], processor.drop_samples)
    assert measurement.size == ORDER**2                       # one value per pair

    image = processor.reconstruct(measurement)
    truth = processor.simulated_target()
    assert image.shape == truth.shape == (ORDER, ORDER)
    # The simulator images the object at the stored 32x32 resolution; the
    # reconstruction is its 8x8 block average, up to the global scale.
    blocks = load_phantom(processor.daq.phantom, ORDER * UPSAMPLE)
    blocks = blocks.reshape(ORDER, UPSAMPLE, ORDER, UPSAMPLE).mean(axis=(1, 3))
    assert np.corrcoef(image.ravel(), blocks.ravel())[0, 1] > 0.999


@pytest.mark.parametrize("differential", [True, False])
def test_simulated_acquisition_with_a_subsampled_folder(tmp_path, differential):
    """Only some patterns of the basis: fewer values than pixels, still works."""
    frames, H = hadamard_pairs()
    keep = np.sort(np.random.default_rng(1).choice(ORDER**2, 24, replace=False))
    if differential:
        frames = frames.reshape(ORDER**2, 2, *frames.shape[1:])[keep]
        frames = frames.reshape(-1, *frames.shape[2:])
    else:
        frames = frames[0::2][keep]
    processor = AcquisitionProcessor(simulate=True)
    processor.init_dmd()
    processor.pattern_folder = str(write_folder(tmp_path, frames))

    processor.build_sequence(load_from_folder=True)
    processor.load_current_sequence()
    assert processor.number_of_patterns == frames.shape[0]
    assert processor.differential is differential
    assert processor.p.Mmatrix.shape == (keep.size, ORDER**2)
    if differential:
        assert np.array_equal(processor.p.Mmatrix, H[keep])

    raw = processor.acquire()
    measurement = processor.chopper(raw[1, :], raw[0, :], processor.drop_samples)
    assert measurement.shape == (1, keep.size)
    image = processor.reconstruct(measurement, method="ridge")
    assert image.shape == (ORDER, ORDER)


def test_sampling_ratio_keeps_the_first_pairs_of_a_folder(tmp_path):
    frames, H = hadamard_pairs()
    processor = AcquisitionProcessor(simulate=True)
    processor.init_dmd()
    processor.pattern_folder = str(write_folder(tmp_path, frames))
    processor.sampling_ratio = 0.25

    processor.build_sequence(load_from_folder=True)
    s = ORDER**2 // 4
    assert processor.number_of_patterns == 2 * s          # +/- frames
    assert np.array_equal(processor.p.Mmatrix, H[:s])


@pytest.mark.skipif(
    not (BUNDLED / "base08_128x128_S").is_dir(),
    reason="bundled pattern folders not present",
)
@pytest.mark.parametrize(
    ("name", "side"), [("base08_128x128_S", 8), ("base08_128x128_C", 128)]
)
def test_bundled_8x8_sets(name, side):
    folder = read_pattern_folder(BUNDLED / name)
    assert folder.differential
    assert folder.projected.shape == (128, 128, 128)
    assert folder.side == side
    if side == 8:
        M = folder.matrix
        assert np.array_equal(M @ M.T, 64 * np.eye(64))  # an exact Hadamard set
