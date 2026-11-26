#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   user_data.py
@Author  :   Marcos Obando
@Desc    :   Load measurements and pattern matrices recorded elsewhere.

Two things are needed to reconstruct data that was not acquired by this
plugin:

* a **measurement**: one detector value per projected pattern, ``y``;
* the **pattern matrix** that produced it, ``M`` (one pattern per row), unless
  the patterns are one of the sets the plugin builds itself (Hadamard,
  scrambled Hadamard, random) -- then building that set in the Patterns tab
  gives the same ``M``.

Supported files: ``.mat`` (MATLAB, v5/v7), ``.npy``, ``.npz``, ``.csv`` and
``.txt`` (comma, semicolon, tab or whitespace separated). Files with several
variables are searched for a conventional name (see :data:`MEASUREMENT_KEYS`
and :data:`MATRIX_KEYS`); pass ``key=`` to pick one explicitly.
'''

from pathlib import Path

import numpy as np

__all__ = [
    "MEASUREMENT_KEYS",
    "MATRIX_KEYS",
    "SUPPORTED_SUFFIXES",
    "load_array",
    "load_measurement",
    "load_pattern_matrix",
    "ground_truth_source",
    "load_ground_truth",
    "measurement_image",
]

#: Variable names tried, in order, for a measurement. ``a`` is what the
#: plugin's own *Save measurement* writes.
MEASUREMENT_KEYS = ("a", "y", "measurement", "measurements", "meas", "data")

#: Variable names tried, in order, for a pattern matrix.
MATRIX_KEYS = ("M", "Mmatrix", "H", "A", "matrix", "patterns")

#: Variable names tried, in order, for a ground-truth image in .mat/.npz.
GROUND_TRUTH_KEYS = ("x", "truth", "ground_truth", "gt", "image", "img")

SUPPORTED_SUFFIXES = (".mat", ".npy", ".npz", ".csv", ".txt")


def _numeric_variables(mapping):
    """Name -> array for the numeric (non-metadata) entries of a mapping."""
    out = {}
    for name, value in mapping.items():
        if name.startswith("__"):
            continue  # .mat header, version, globals
        arr = np.asarray(value)
        if arr.dtype.kind in "biuf" and arr.size > 0:
            out[name] = arr
    return out


def _pick(variables, key, preferred, path):
    if key is not None:
        if key not in variables:
            raise KeyError(
                f"{path.name} has no numeric variable '{key}'. "
                f"Available: {', '.join(variables) or 'none'}"
            )
        return variables[key]
    for name in preferred:
        if name in variables:
            return variables[name]
    if len(variables) == 1:
        return next(iter(variables.values()))
    raise KeyError(
        f"{path.name} holds several variables ({', '.join(variables)}) and "
        f"none has a recognised name ({', '.join(preferred)}). Rename the one "
        "to use, or pass key=..."
    )


def load_array(path, key=None, preferred=()):
    """
    Read one numeric array from ``path``.

    Parameters
    ----------
    path : str or Path
    key : str or None
        Variable to read from ``.mat``/``.npz`` files. ``None`` tries
        ``preferred`` in order, then falls back to the only numeric variable.
    preferred : sequence of str
        Names to try when ``key`` is None.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            return _pick(_numeric_variables(dict(npz)), key, preferred, path)
    if suffix == ".mat":
        import scipy.io

        try:
            contents = scipy.io.loadmat(str(path))
        except NotImplementedError:  # v7.3 files are HDF5
            raise ValueError(
                f"{path.name} is a MATLAB v7.3 (HDF5) file, which scipy cannot "
                "read. Re-save it in MATLAB with save(..., '-v7'), or export "
                "the variable to .npy/.csv."
            ) from None
        return _pick(_numeric_variables(contents), key, preferred, path)
    if suffix in (".csv", ".txt"):
        text = path.read_text()
        for delimiter in (",", ";", "\t", None):
            try:
                return np.loadtxt(text.splitlines(), delimiter=delimiter, ndmin=1)
            except ValueError:
                continue
        raise ValueError(f"Could not parse {path.name} as numbers.")

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        f"Use one of: {', '.join(SUPPORTED_SUFFIXES)}"
    )


def load_measurement(path, key=None):
    """
    One detector value per pattern, as a flat float vector.

    Any shape is accepted (a row, a column, or an image-shaped array as the
    plugin saves it) and flattened in row-major order, which is the order the
    reconstruction expects: value ``k`` belongs to pattern (matrix row) ``k``.
    """
    y = np.asarray(
        load_array(path, key=key, preferred=MEASUREMENT_KEYS), dtype=float
    ).reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError(f"{Path(path).name} contains NaN or infinite values.")
    return y


def load_pattern_matrix(path, key=None):
    """
    A pattern matrix ``M`` of shape ``(n_patterns, n_pixels)``.

    Accepted layouts:

    * ``(n_patterns, n_pixels)`` -- one flattened pattern per row (row-major,
      i.e. ``pattern.reshape(-1)`` in numpy, ``reshape(pattern.', 1, [])`` in
      MATLAB);
    * ``(n_patterns, side, side)`` -- a stack of square pattern images.

    ``n_pixels`` must be a perfect square, since the reconstruction is a
    square ``side x side`` image.
    """
    M = np.asarray(load_array(path, key=key, preferred=MATRIX_KEYS), dtype=float)
    name = Path(path).name
    if M.ndim == 3:
        if M.shape[1] != M.shape[2]:
            raise ValueError(
                f"{name}: a pattern stack must be (n_patterns, side, side), "
                f"got {M.shape}."
            )
        M = M.reshape(M.shape[0], -1)
    if M.ndim != 2:
        raise ValueError(
            f"{name}: expected a 2-D matrix (n_patterns, n_pixels) or a 3-D "
            f"stack (n_patterns, side, side), got shape {M.shape}."
        )
    side = int(round(np.sqrt(M.shape[1])))
    if side * side != M.shape[1]:
        if M.shape[0] == int(round(np.sqrt(M.shape[0]))) ** 2:
            hint = " It looks transposed: patterns must be rows, not columns."
        else:
            hint = ""
        raise ValueError(
            f"{name}: each pattern has {M.shape[1]} pixels, which is not a "
            f"square number, so it cannot form a square image.{hint}"
        )
    if not np.isfinite(M).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return M


def ground_truth_source(path, key=None):
    """
    What the simulator should image for ground-truth file ``path``: the path
    itself for an image file (PNG, TIFF, JPEG, ... read like ``--phantom``),
    or the 2-D array held in a data file (``.npy``/``.npz``/``.mat``/
    ``.csv``/``.txt``). Either is accepted by ``hardware.load_phantom``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        return str(path)

    image = np.squeeze(np.asarray(
        load_array(path, key=key, preferred=GROUND_TRUTH_KEYS), dtype=float
    ))
    if image.ndim == 1:
        side = int(round(np.sqrt(image.size)))
        if side * side != image.size:
            raise ValueError(
                f"{path.name}: {image.size} values do not form a square image."
            )
        image = image.reshape(side, side)
    if image.ndim not in (2, 3):
        raise ValueError(
            f"{path.name}: expected a 2-D image, got shape {image.shape}."
        )
    return image


def load_ground_truth(path, n, key=None):
    """
    A reference image at the reconstruction size ``n x n``, in [0, 1].

    See :func:`ground_truth_source` for the accepted files. Colour is
    converted to grayscale, intensities are min-max scaled to [0, 1], and the
    image is resampled to ``n x n`` so it lines up pixel for pixel with a
    reconstruction from an order-``n`` pattern set. A non-square image is
    stretched, not cropped: crop it to the imaged field of view first.
    """
    from ..hardware import load_phantom

    return load_phantom(ground_truth_source(path, key=key), n)


def measurement_image(y):
    """
    ``y`` shaped for display as a napari layer: ``(side, side)`` when the
    number of values is a perfect square (a full pattern set, as the plugin's
    own acquisitions are), else a single row ``(1, n)``. Either way the
    reconstruction reads it back flattened, in the original order.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    side = int(round(np.sqrt(y.size)))
    if side * side == y.size:
        return y.reshape(side, side)
    return y.reshape(1, -1)
