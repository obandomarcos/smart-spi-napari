#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   pattern_folder.py
@Author  :   Marcos Obando
@Desc    :   Read a folder of pattern images for projection and reconstruction.

A pattern folder holds one image per projected frame, e.g.
``patterns/base08_128x128_S/base8_128x128_Simg_00000.bmp ...``. Two things are
derived from it:

* the **projected** frames, exactly as they go to the DMD, in file order;
* the **reconstruction matrix**, one row per measurement value.

They differ when the set is **differential**: frames come in
positive/negative pairs (frame ``2k+1`` is the complement of frame ``2k``,
within the illuminated area), the detector readings are subtracted pairwise,
``y_k = y(2k) - y(2k+1)``, and the matrix row is ``P(2k) - P(2k+1)``. This
cancels background and detector offset and gives ``+-1`` (e.g. Hadamard)
patterns from binary mirrors.

They also differ in resolution when patterns are stored upsampled, as an
8x8 basis saved as 128x128 images: the reconstruction matrix is taken at the
native resolution (the largest block size all frames are constant on), so
an order-8 set reconstructs an 8x8 image from its 64 measurements instead
of an underdetermined 128x128 one.
'''

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "IMAGE_SUFFIXES",
    "PatternFolder",
    "find_pattern_files",
    "read_pattern_folder",
]

IMAGE_SUFFIXES = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")


def _natural_key(path):
    """'img_2' before 'img_10', whatever the zero padding."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def find_pattern_files(folder):
    """
    The pattern images in ``folder``, in natural (numeric) order.

    Non-image files (notes, ``desktop.ini``, Windows ``:Zone.Identifier``
    streams, hidden files) are ignored. A folder whose only content is a single
    subfolder -- as in ``circular_base64_128x128/base64_128x128/`` -- is
    descended into.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Pattern folder not found: {folder}")

    entries = [p for p in folder.iterdir() if not p.name.startswith(".")]
    files = [
        p for p in entries
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if files:
        return sorted(files, key=_natural_key)

    subfolders = [p for p in entries if p.is_dir()]
    if len(subfolders) == 1:
        return find_pattern_files(subfolders[0])
    raise FileNotFoundError(
        f"No pattern images ({', '.join(IMAGE_SUFFIXES)}) in {folder}"
        + (
            f"; it has {len(subfolders)} subfolders, pick one of them."
            if subfolders else "."
        )
    )


@dataclass
class PatternFolder:
    """What a pattern folder holds, ready for the DMD and the reconstruction."""

    #: (n_frames, h, w) uint8 in {0, 1}: what is projected, in order.
    projected: np.ndarray
    #: (n_measurements, side**2) float: one row per (combined) measurement.
    matrix: np.ndarray
    #: True when frames are positive/negative pairs to subtract.
    differential: bool
    #: Reconstruction image side (native resolution of the patterns).
    side: int
    #: The directory the images were read from.
    folder: Path

    def describe(self):
        n = self.projected.shape[0]
        kind = f"{n // 2} +/- pairs" if self.differential else f"{n} frames"
        h, w = self.projected.shape[1:]
        res = f"{h}x{w}" + (
            f" -> {self.side}x{self.side}" if self.side != h else ""
        )
        return f"{self.folder.name}: {kind}, {res}"


def _read_frames(files):
    from PIL import Image

    from ..hardware import _to_grayscale

    frames = []
    shape = None
    for path in files:
        with Image.open(path) as img:
            if img.mode not in ("1", "L", "LA", "RGB", "RGBA", "I", "I;16", "F"):
                img = img.convert("RGB")  # palette etc.
            frame = _to_grayscale(np.asarray(img))
        if shape is None:
            shape = frame.shape
        elif frame.shape != shape:
            raise ValueError(
                f"{path.name} is {frame.shape[1]}x{frame.shape[0]} but the "
                f"first pattern is {shape[1]}x{shape[0]}: all patterns in a "
                "folder must have the same size."
            )
        frames.append(frame)
    return np.stack(frames).astype(float)


def _binarise(frames):
    """
    {0, 1} frames. Binary DMD patterns are often saved as 0/1 (as the bundled
    sets are) or 0/255; anything else is thresholded halfway.
    """
    lo, hi = frames.min(), frames.max()
    if hi == lo:
        return np.full(frames.shape, 1 if hi > 0 else 0, dtype=np.uint8)
    return (frames > (lo + hi) / 2).astype(np.uint8)


def _is_differential(frames):
    """Consecutive frames are complements within one fixed illuminated area."""
    if frames.shape[0] < 2 or frames.shape[0] % 2:
        return False
    pair_sum = frames[0::2].astype(np.int16) + frames[1::2]
    support = pair_sum[0]
    return bool(
        support.any()
        and support.max() == 1
        and (pair_sum == support).all()
    )


def _native_block(frames):
    """Largest block size every frame is constant on (1 if none)."""
    h, w = frames.shape[1:]
    for f in range(min(h, w), 1, -1):
        if h % f or w % f:
            continue
        small = frames[:, ::f, ::f]
        if np.array_equal(np.repeat(np.repeat(small, f, axis=1), f, axis=2), frames):
            return f
    return 1


def read_pattern_folder(folder):
    """Read, binarise and analyse a folder of pattern images."""
    files = find_pattern_files(folder)
    projected = _binarise(_read_frames(files))

    h, w = projected.shape[1:]
    if h != w:
        raise ValueError(
            f"Patterns are {w}x{h}; reconstruction needs square patterns."
        )

    differential = _is_differential(projected)
    if differential:
        rows = projected[0::2].astype(np.int8) - projected[1::2].astype(np.int8)
    else:
        rows = projected.astype(np.int8)

    block = _native_block(rows)
    native = rows[:, ::block, ::block]
    side = native.shape[1]

    return PatternFolder(
        projected=projected,
        matrix=native.reshape(native.shape[0], -1).astype(float),
        differential=differential,
        side=side,
        folder=Path(files[0]).parent,
    )
