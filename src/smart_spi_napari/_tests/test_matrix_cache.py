"""
Tests for the on-disk measurement-matrix cache.

The cache must be an invisible optimisation: byte-identical matrices, and a
broken or read-only cache directory must never stop an acquisition.
"""

import numpy as np
import pytest
from scipy.linalg import hadamard

from smart_spi_napari.processors import matrix_cache
from smart_spi_napari.processors.matrix_cache import (
    build_matrix,
    cache_dir,
    cached_kinds,
    clear_cache,
    get_matrix,
    matrix_path,
    precompute,
)
from smart_spi_napari.processors.patternGeneration import CSpattern

ORDER = 8


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Point the cache at a temporary directory for the duration of a test."""
    monkeypatch.setenv("SMARTSPI_CACHE_DIR", str(tmp_path / "matrices"))
    return tmp_path / "matrices"


def legacy_matrix(kind, order, seed=122):
    """Exactly how CSpattern built these before the cache existed."""
    np.random.seed(seed)
    K = order**2
    if kind == "hadamard":
        return hadamard(K, dtype=np.int8)
    if kind == "raster_scan":
        return np.eye(K, K, dtype=np.int8)
    if kind == "scrambledh":
        H = hadamard(K, dtype=np.int8)
        identity = np.eye(K, dtype=np.int8)
        Pr = identity[np.random.permutation(K), :]
        Pc = identity[np.random.permutation(K), :]
        return np.matmul(Pr, np.matmul(H, Pc))
    if kind == "bernoulli":
        return (np.random.binomial(1, 1 / 2, (K, K)) * 2 - 1).astype(np.int8)
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", cached_kinds())
def test_cached_matrix_is_identical_to_the_legacy_construction(kind):
    """The optimisation must not change a single entry."""
    assert np.array_equal(
        np.asarray(get_matrix(kind, ORDER)), legacy_matrix(kind, ORDER)
    )


@pytest.mark.parametrize("kind", cached_kinds())
def test_first_use_writes_the_file_and_later_use_reads_it(kind, isolated_cache):
    path = matrix_path(kind, ORDER)
    assert not path.exists()

    first = np.array(get_matrix(kind, ORDER))
    assert path.exists()

    second = np.array(get_matrix(kind, ORDER))
    assert np.array_equal(first, second)


def test_cache_directory_follows_the_environment(isolated_cache):
    assert cache_dir() == isolated_cache


def test_use_cache_false_neither_reads_nor_writes():
    path = matrix_path("hadamard", ORDER)
    matrix = get_matrix("hadamard", ORDER, use_cache=False)
    assert not path.exists()
    assert np.array_equal(matrix, legacy_matrix("hadamard", ORDER))


def test_seeded_kinds_get_one_file_per_seed():
    assert matrix_path("bernoulli", ORDER, seed=1) != matrix_path(
        "bernoulli", ORDER, seed=2
    )
    assert not np.array_equal(
        get_matrix("bernoulli", ORDER, seed=1),
        get_matrix("bernoulli", ORDER, seed=2),
    )


def test_seed_independent_kinds_share_one_file():
    assert matrix_path("hadamard", ORDER, seed=1) == matrix_path(
        "hadamard", ORDER, seed=2
    )


def test_a_corrupt_cache_file_is_rebuilt_not_trusted():
    path = matrix_path("hadamard", ORDER)
    get_matrix("hadamard", ORDER)
    assert path.exists()

    path.write_bytes(b"not a numpy file")

    matrix = get_matrix("hadamard", ORDER)
    assert np.array_equal(matrix, legacy_matrix("hadamard", ORDER))


def test_an_unwritable_cache_still_returns_the_matrix(monkeypatch):
    """A read-only home directory must degrade, not break acquisition."""

    def refuse(*args, **kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(matrix_cache.np, "save", refuse)
    matrix = get_matrix("hadamard", ORDER)
    assert np.array_equal(matrix, legacy_matrix("hadamard", ORDER))


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="Cannot build matrix"):
        build_matrix("fourier", ORDER)


def test_precompute_writes_the_requested_set(isolated_cache):
    entries = precompute(kinds=["hadamard"], orders=[4, 8], verbose=False)
    assert len(entries) == 2
    assert all(path.exists() for _kind, _order, path, _size in entries)


def test_precompute_skips_orders_hadamard_cannot_represent(isolated_cache):
    # 6**2 = 36 is not a power of two, so scipy's hadamard would raise.
    entries = precompute(kinds=["hadamard"], orders=[6, 8], verbose=False)
    assert [order for _k, order, *_ in entries] == [8]


def test_clear_cache_empties_the_directory():
    get_matrix("hadamard", ORDER)
    assert clear_cache() >= 1
    assert list(cache_dir().glob("*.npy")) == []


@pytest.mark.parametrize("kind", cached_kinds())
def test_cspattern_matches_the_legacy_matrix(kind):
    pattern = CSpattern(kind, ORDER)
    assert np.array_equal(
        np.asarray(pattern.Mmatrix), legacy_matrix(kind, ORDER)
    )


def test_scrambled_permutation_matrices_still_reproduce_the_matrix():
    """Pr/Pc are lazy now; they must still satisfy M == Pr @ H @ Pc."""
    pattern = CSpattern("scrambledh", ORDER)
    H = hadamard(ORDER**2, dtype=np.int8)
    rebuilt = np.matmul(pattern.Pr, np.matmul(H, pattern.Pc))
    assert np.array_equal(rebuilt, np.asarray(pattern.Mmatrix))


def test_permutation_matrices_are_absent_for_other_pattern_types():
    pattern = CSpattern("hadamard", ORDER)
    with pytest.raises(AttributeError, match="only exists for 'scrambledh'"):
        pattern.Pr


# -- a cached matrix must behave exactly like a freshly built one -------------


@pytest.mark.parametrize("method", ["ConvertToPosNeg", "TurnOffCW"])
def test_stack_stays_writable_when_loaded_from_cache(method):
    """
    CSpattern.stack is a view of the matrix and these methods assign into it.
    A read-only mapping would make them raise on the second run only -- once
    the cache file existed -- so this is a warm-cache test by construction.
    """
    CSpattern("hadamard", ORDER)                    # populate the cache
    pattern = CSpattern("hadamard", ORDER)          # now served from disk
    getattr(pattern, method)()                      # must not raise


def test_mutating_one_pattern_does_not_affect_the_next():
    """Each caller gets an independently mutable array, as before the cache."""
    CSpattern("hadamard", ORDER)

    first = CSpattern("hadamard", ORDER)
    first.TurnOffCW()

    second = CSpattern("hadamard", ORDER)
    assert np.array_equal(
        np.asarray(second.Mmatrix), legacy_matrix("hadamard", ORDER)
    )


def test_writes_never_reach_the_cache_file():
    """Copy-on-write: modified pages are private, the file is untouched."""
    path = matrix_path("hadamard", ORDER)
    get_matrix("hadamard", ORDER)
    before = path.read_bytes()

    matrix = get_matrix("hadamard", ORDER)
    matrix[0, 0] = 42
    del matrix

    assert path.read_bytes() == before
    assert np.array_equal(
        np.asarray(get_matrix("hadamard", ORDER)),
        legacy_matrix("hadamard", ORDER),
    )
