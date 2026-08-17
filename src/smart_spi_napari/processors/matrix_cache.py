#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   matrix_cache.py
@Author  :   Marcos Obando
@Desc    :   Build measurement matrices once, reuse them forever.

A measurement matrix has ``order**2`` rows of ``order**2`` entries, so it grows
as ``order**4``: order 64 is 16 MB of int8, order 128 is 256 MB. Building one
every time a sequence is loaded wastes real time, so this module keeps them on
disk as ``.npy`` and memory-maps them back.

Cache location, in priority order:

    $SMARTSPI_CACHE_DIR
    $XDG_CACHE_HOME/smart-spi-napari/matrices
    ~/.cache/smart-spi-napari/matrices

Every matrix here is a deterministic function of ``(kind, order, seed)``, so a
cached file is always reproducible; delete the directory at any time and it is
rebuilt on demand. Precompute a set with ``smart-spi --build-matrices``.
'''

import os
from pathlib import Path

import numpy as np

__all__ = [
    "cache_dir",
    "cached_kinds",
    "matrix_path",
    "build_matrix",
    "get_matrix",
    "precompute",
    "clear_cache",
]

#: Pattern types with a deterministic matrix worth caching. 'fourier' builds no
#: matrix and 'from_matrix' supplies its own, so neither appears here.
_KINDS = ("hadamard", "scrambledh", "bernoulli", "raster_scan")

# Deliberately no in-process memo of the arrays themselves. Callers mutate what
# they get back -- CSpattern exposes `stack` as a view of the matrix and
# ConvertToPosNeg/TurnOffCW assign into it -- so handing the same object to two
# callers would let one corrupt the other. Every call returns an independently
# mutable array, which is what building from scratch used to guarantee. A fresh
# copy-on-write mmap costs about a millisecond, so there is nothing to gain.


def cached_kinds():
    """Pattern types this module can cache."""
    return list(_KINDS)


def cache_dir():
    """Directory holding the cached matrices, created on demand."""
    override = os.environ.get("SMARTSPI_CACHE_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("XDG_CACHE_HOME")
        root = Path(base) if base else Path.home() / ".cache"
        path = root / "smart-spi-napari" / "matrices"
    path.mkdir(parents=True, exist_ok=True)
    return path


def matrix_path(kind, order, seed=122):
    """Where the matrix for ``(kind, order, seed)`` lives."""
    if kind in ("hadamard", "raster_scan"):
        # Seed-independent, so one file serves every seed.
        name = f"{kind}_{int(order)}.npy"
    else:
        name = f"{kind}_{int(order)}_seed{int(seed)}.npy"
    return cache_dir() / name


def build_matrix(kind, order, seed=122):
    """
    Construct a measurement matrix from scratch, ignoring any cache.

    Reproduces exactly what CSpattern used to build inline, including the
    ``np.random.seed`` call and the order in which the two permutations are
    drawn for 'scrambledh'.
    """
    from scipy.linalg import hadamard

    order = int(order)
    K = order**2

    if kind == "hadamard":
        return hadamard(K, dtype=np.int8)

    if kind == "raster_scan":
        return np.eye(K, K, dtype=np.int8)

    np.random.seed(int(seed))

    if kind == "scrambledh":
        H = hadamard(K, dtype=np.int8)
        perm_r = np.random.permutation(K)
        perm_c = np.random.permutation(K)
        # Identical to Pr @ (H @ Pc) with Pr = I[perm_r], Pc = I[perm_c], but
        # as pure indexing: multiplying by a permutation matrix is a K**3
        # matmul that only ever moves rows and columns around.
        return np.ascontiguousarray(H[:, np.argsort(perm_c)][perm_r, :])

    if kind == "bernoulli":
        return (np.random.binomial(1, 1 / 2, (K, K)) * 2 - 1).astype(np.int8)

    raise ValueError(
        f"Cannot build matrix for '{kind}'. Known: {', '.join(_KINDS)}"
    )


def get_matrix(kind, order, seed=122, use_cache=True, mmap=True):
    """
    Return the measurement matrix, from memory, then disk, then by building it.

    Parameters
    ----------
    use_cache : bool
        False rebuilds and does not touch the disk cache at all.
    mmap : bool
        Memory-map the cached file instead of reading it into RAM. The OS page
        cache makes repeated use as fast as a normal array while keeping large
        matrices out of the process's resident set until touched.

        Mapped copy-on-write ('c'), not read-only ('r'): CSpattern exposes
        ``stack`` as a *view* of the matrix, and methods like ConvertToPosNeg
        and TurnOffCW assign into it. Copy-on-write keeps those working --
        modified pages become private to the process -- while guaranteeing the
        cache file on disk is never altered.

    A cache that cannot be read or written is never fatal: the matrix is simply
    built in memory, so a read-only or full home directory degrades to the old
    behaviour instead of breaking acquisition.
    """
    order = int(order)

    if not use_cache:
        return build_matrix(kind, order, seed)

    path = matrix_path(kind, order, seed) if kind in _KINDS else None

    if path is not None and path.exists():
        try:
            return np.load(path, mmap_mode="c" if mmap else None)
        except (OSError, ValueError):
            # Truncated or corrupt file, e.g. an interrupted write: rebuild it.
            try:
                path.unlink()
            except OSError:
                pass

    matrix = build_matrix(kind, order, seed)

    if path is not None:
        _save_atomically(path, matrix)

    return matrix


def _save_atomically(path, matrix):
    """
    Write via a temporary file and rename, so a crash or a second process
    never leaves a half-written matrix that would later load as garbage.
    """
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    try:
        np.save(temporary, matrix)
        os.replace(temporary, path)
    except OSError:
        # Read-only or full disk: caching is an optimisation, not a
        # requirement, so carry on with the in-memory matrix.
        try:
            temporary.unlink()
        except OSError:
            pass


def precompute(kinds=None, orders=(4, 8, 16, 32, 64), seed=122, verbose=True):
    """
    Build and store a set of matrices ahead of time.

    Returns the list of (kind, order, path, bytes) actually written or already
    present. Orders whose square is not a power of two are skipped for the
    Hadamard-based kinds, which is what scipy requires.
    """
    import time

    kinds = list(kinds) if kinds else list(_KINDS)
    written = []

    for kind in kinds:
        for order in orders:
            order = int(order)
            if kind in ("hadamard", "scrambledh") and not _is_power_of_two(
                order**2
            ):
                if verbose:
                    print(f"  skip {kind} order {order}: order**2 must be a power of 2")
                continue

            path = matrix_path(kind, order, seed)
            if path.exists():
                if verbose:
                    print(f"  have {kind} order {order} -> {path.name}")
                written.append((kind, order, path, path.stat().st_size))
                continue

            start = time.perf_counter()
            matrix = build_matrix(kind, order, seed)
            _save_atomically(path, matrix)
            elapsed = time.perf_counter() - start
            size = path.stat().st_size if path.exists() else matrix.nbytes
            if verbose:
                print(
                    f"  built {kind} order {order} in {elapsed:.2f}s "
                    f"-> {path.name} ({size / 2**20:.1f} MB)"
                )
            written.append((kind, order, path, size))
            del matrix

    return written


def clear_cache():
    """Delete every cached matrix. Returns how many files were removed."""
    removed = 0
    for path in cache_dir().glob("*.npy"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _is_power_of_two(value):
    return value > 0 and value & (value - 1) == 0
