#!/usr/bin/env python3
"""
Compare reconstruction methods on real SPI measurements from 2024-10-29 data.

This script loads actual experimental measurements and compares:
- Backprojection (Hadamard pseudoinverse)
- Ridge regression (GCV-optimized regularization)
- Total Variation (TV) regularization
- DPIR (plug-and-play with DRUNet)
- DDS (Decomposed Diffusion Sampling)
- DPS (Diffusion Posterior Sampling)

Data format:
- Raw .mat files contain the bucket signal under key "I2" (N = 128*128 values)
- Supports partial sampling via compression_ratio parameter (e.g., 0.3 = 30% of measurements)

Filesystem layout:
- All paths are resolved relative to this file's directory, so the script works
  whether ``pcam`` is used as a package (``python -m pcam.compare_real_spi``) or
  run directly from inside it (``python compare_real_spi.py``).
- Measurement data is looked up in ``2024-10-29/`` (or ``data/2024-10-29/``).
- Datasets and their filename prefixes are auto-discovered from the data dir.
- Diffusion-model / DRUNet weights are optional: methods whose weights are
  missing are skipped instead of aborting the run.
"""

import os
import sys
import functools

# Force unbuffered output for nohup/background execution
print = functools.partial(print, flush=True)

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.linalg import hadamard
from skimage.metrics import structural_similarity
from pathlib import Path
from datetime import datetime
import argparse
import re
import pickle


# --------------------------------------------------------------------------
# Imports that work both as a package module and as a standalone script
# --------------------------------------------------------------------------

if __package__:
    from ..processors.diffusion_pcam import DiffusionModelPCam
    from .reconstruction_methods import (
        DRUNetDenoiser, dpir_reconstruction, tv_reconstruction as tv_reconstruction_torch,
        dds_reconstruction, dps_reconstruction
    )
else:
    # Run directly (cwd inside the package): make the package importable by
    # putting its parent on sys.path and importing under the package name, so
    # that the modules' own relative imports keep working.
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR.parent) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR.parent))
    _pkg = _PKG_DIR.name
    _diffusion = __import__('smart_spi_napari.processors.diffusion_pcam', fromlist=['DiffusionModelPCam'])
    _recon = __import__(f'{_pkg}.reconstruction_methods',
                        fromlist=['DRUNetDenoiser', 'dpir_reconstruction', 'tv_reconstruction',
                                  'dds_reconstruction', 'dps_reconstruction'])
    DiffusionModelPCam = _diffusion.DiffusionModelPCam
    DRUNetDenoiser = _recon.DRUNetDenoiser
    dpir_reconstruction = _recon.dpir_reconstruction
    tv_reconstruction_torch = _recon.tv_reconstruction
    dds_reconstruction = _recon.dds_reconstruction
    dps_reconstruction = _recon.dps_reconstruction


PKG_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Optimal Scale Normalization
# --------------------------------------------------------------------------

def optimal_scale_normalize(recon: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Normalize reconstruction using optimal scaling.

    Finds α* = argmin_α ||α * recon - reference||²
    Solution: α* = <recon, reference> / ||recon||²

    Args:
        recon: Reconstructed image
        reference: Ground truth reference image

    Returns:
        Optimally scaled reconstruction
    """
    recon_flat = recon.flatten()
    ref_flat = reference.flatten()
    alpha = np.dot(recon_flat, ref_flat) / (np.dot(recon_flat, recon_flat) + 1e-10)
    return alpha * recon


def minmax_norm(img: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] using min-max normalization.

    Args:
        img: Input image

    Returns:
        Normalized image in [0, 1]
    """
    img_min = img.min()
    img_max = img.max()
    return (img - img_min) / (img_max - img_min + 1e-10)


# --------------------------------------------------------------------------
# Total Variation Reconstruction
# --------------------------------------------------------------------------

def tv_reconstruction(y, A, image_shape, lambda_tv=0.1, max_iters=50, tol=1e-5):
    """
    Total Variation regularized reconstruction using FISTA.

    Solves: min_x  (1/2)||Ax - y||^2 + lambda_tv * TV(x)

    Args:
        y: Measurements (m,)
        A: Measurement matrix (m, n)
        image_shape: Tuple (H, W) for image dimensions
        lambda_tv: TV regularization weight
        max_iters: Maximum FISTA iterations
        tol: Convergence tolerance

    Returns:
        x: Reconstructed image (H, W)
    """
    from skimage.restoration import denoise_tv_chambolle

    H, W = image_shape

    # Use backprojection initialization (fast)
    x = A.T @ y

    # Step size: use conservative value
    step = 1.0
    print(A)
    for it in range(max_iters):
        # Gradient step on data fidelity
        grad = A.T @ (A @ x - y)
        z = x - step * grad

        # TV proximal operator using skimage
        z_img = z.reshape(H, W)
        x_new = denoise_tv_chambolle(z_img, weight=lambda_tv * step, max_num_iter=50).flatten()

        # Check convergence
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + 1e-10) < tol:
            break

        x = x_new

    return x.reshape(H, W)


def _tv_prox_chambolle(img, tau, max_iters=50, tol=1e-4):
    """
    Proximal operator for isotropic TV using Chambolle's projection algorithm.

    Solves: prox_{tau*TV}(img) = argmin_x (1/2)||x - img||^2 + tau * TV(x)

    Args:
        img: Input image (H, W)
        tau: Proximal parameter
        max_iters: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Denoised image (H, W)
    """
    H, W = img.shape

    # Initialize dual variables (gradient field)
    p = np.zeros((H, W, 2), dtype=img.dtype)

    # Step size for Chambolle's algorithm
    dt = 0.25

    for _ in range(max_iters):
        # Compute divergence of p
        div_p = _divergence(p)

        # Gradient of (div(p) - img/tau) per Chambolle's formulation
        grad = _gradient(div_p - img / tau)

        # Semi-implicit update with built-in projection (Chambolle 2004)
        # p_new = (p + dt * grad) / (1 + dt * |grad|)
        grad_norm = np.sqrt(grad[:, :, 0]**2 + grad[:, :, 1]**2)
        denom = 1.0 + dt * grad_norm
        p_new = np.zeros_like(p)
        p_new[:, :, 0] = (p[:, :, 0] + dt * grad[:, :, 0]) / denom
        p_new[:, :, 1] = (p[:, :, 1] + dt * grad[:, :, 1]) / denom

        # Check convergence
        if np.max(np.abs(p_new - p)) < tol:
            p = p_new
            break

        p = p_new

    # Final reconstruction: x = img - tau * div(p)
    return img - tau * _divergence(p)


def _gradient(img):
    """Compute forward differences gradient."""
    H, W = img.shape
    grad = np.zeros((H, W, 2), dtype=img.dtype)
    # Horizontal gradient (with Neumann boundary)
    grad[:-1, :, 0] = img[1:, :] - img[:-1, :]
    # Vertical gradient
    grad[:, :-1, 1] = img[:, 1:] - img[:, :-1]
    return grad


def _divergence(p):
    """Compute divergence (negative adjoint of gradient)."""
    H, W = p.shape[:2]
    div = np.zeros((H, W), dtype=p.dtype)
    # Horizontal component
    div[1:-1, :] = p[1:-1, :, 0] - p[:-2, :, 0]
    div[0, :] = p[0, :, 0]
    div[-1, :] = -p[-2, :, 0]
    # Vertical component
    div[:, 1:-1] += p[:, 1:-1, 1] - p[:, :-2, 1]
    div[:, 0] += p[:, 0, 1]
    div[:, -1] += -p[:, -2, 1]
    return div


def _gcv_tv_lambda(y, A, image_shape, lambdas=None):
    """
    Select TV lambda using a simplified GCV-like criterion.

    Since TV is non-linear, we use Ridge GCV as a proxy and scale for TV.
    """
    if lambdas is None:
        lambdas = np.logspace(-4, 1, 20)

    n = image_shape[0] * image_shape[1]
    ATA = A.T @ A
    ATy = A.T @ y

    # Use Ridge GCV as proxy
    try:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        d = s ** 2
        UTy = U.T @ y

        best_gcv = np.inf
        best_lambda = lambdas[len(lambdas) // 2]

        for lam in lambdas:
            f = d / (d + lam)
            y_pred = U @ (f * UTy)
            residual = y - y_pred
            df = np.sum(f)
            m = len(y)
            gcv = np.sum(residual ** 2) / ((1 - df / m) ** 2 + 1e-10)
            if gcv < best_gcv:
                best_gcv = gcv
                best_lambda = lam

        # Scale for TV - use same lambda as Ridge (0.1 was too weak for real SPI)
        return best_lambda * 1.0

    except np.linalg.LinAlgError:
        return 0.01  # Default fallback


# --------------------------------------------------------------------------
# Path resolution helpers
# --------------------------------------------------------------------------

def resolve_path(path, extra_roots=()):
    """
    Resolve `path` against the cwd, this file's directory and its parent.

    Returns the first existing candidate, or None if none exists.
    """
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p if p.exists() else None

    roots = [Path.cwd(), PKG_DIR, PKG_DIR.parent, *[Path(r) for r in extra_roots]]
    for root in roots:
        candidate = root / p
        if candidate.exists():
            return candidate
    return None


def find_data_dir(data_dir=None):
    """Locate the SPI measurement directory."""
    candidates = [data_dir] if data_dir else []
    candidates += ['2024-10-29', 'data/2024-10-29']
    for c in candidates:
        found = resolve_path(c)
        if found is not None and found.is_dir():
            return found
    raise FileNotFoundError(
        f"Could not find the SPI data directory (tried: {[str(c) for c in candidates]}). "
        f"Pass --data_dir explicitly."
    )


def find_drunet_weights(explicit=None):
    """
    Locate DRUNet grayscale weights.

    The deepinv-distributed `drunet_deepinv_gray.pth` has exactly the same
    parameter names/shapes as the DPIR `drunet_gray.pth` for this architecture,
    so the torch hub cache is a valid source.
    """
    candidates = [explicit] if explicit else []
    candidates += [
        'drunet_gray.pth',
        'data/zenodo_18412991/pretrained/drunet_gray.pth',
        'zenodo_18412991/pretrained/drunet_gray.pth',
        'models/drunet_gray.pth',
        'weights/drunet_gray.pth',
        os.path.join(torch.hub.get_dir(), 'checkpoints', 'drunet_deepinv_gray.pth'),
        os.path.join(torch.hub.get_dir(), 'checkpoints', 'drunet_gray.pth'),
        '~/.cache/torch/hub/checkpoints/drunet_deepinv_gray.pth',
    ]
    for c in candidates:
        found = resolve_path(c)
        if found is not None and found.is_file():
            return found
    return None


def find_diffusion_checkpoint(explicit=None):
    """
    Locate a PCam diffusion checkpoint.

    If `explicit` is given but missing, fall back to globbing the usual model
    directories. Returns None when no checkpoint exists (DDS/DPS are skipped).
    """
    found = resolve_path(explicit) if explicit else None
    if found is not None and found.is_file():
        return found

    patterns = [
        'models/pcam/*/*.pt', 'models/*/*.pt', 'models/*.pt', 'checkpoints/*.pt',
        'checkpoint*.pt', '*.pt',   # checkpoint dropped straight into the package root
    ]
    for root in (Path.cwd(), PKG_DIR, PKG_DIR.parent):
        matches = []
        for pattern in patterns:
            matches.extend(sorted(root.glob(pattern)))
        if matches:
            # Prefer 'best_model', otherwise the most recently modified.
            best = [m for m in matches if 'best' in m.name]
            return best[0] if best else max(matches, key=lambda m: m.stat().st_mtime)
    return None


def discover_datasets(data_dir):
    """
    Discover (dataset_name, filename_prefix, n_available) from the data dir.

    Each subdirectory is expected to contain files named `<prefix><index>.mat`.
    Windows `:Zone.Identifier` sidecar files are ignored.
    """
    datasets = []
    for sub in sorted(Path(data_dir).iterdir()):
        if not sub.is_dir():
            continue
        prefixes = {}
        for f in sub.iterdir():
            if f.suffix != '.mat' or 'Zone.Identifier' in f.name:
                continue
            m = re.match(r'^(.*?)(\d+)$', f.stem)
            if not m:
                continue
            prefixes.setdefault(m.group(1), set()).add(int(m.group(2)))
        if not prefixes:
            continue
        # Pick the prefix with the most measurement files.
        prefix, indices = max(prefixes.items(), key=lambda kv: len(kv[1]))
        datasets.append((sub.name, prefix, sorted(indices)))
    return datasets


# --------------------------------------------------------------------------
# Measurement model
# --------------------------------------------------------------------------

def WalshMatrix(n_):
    """Walsh-ordered Hadamard matrix (same as notebook)."""
    N_ = n_ * n_
    # int8 keeps the 16384x16384 matrix at ~268 MB instead of ~2 GB while the
    # entries are only ever +/-1.
    hadamardMatrix = hadamard(N_, dtype=np.int8)
    HadIdx = np.arange(N_)
    M_ = int(np.log2(N_) + 1)

    for i in HadIdx:
        s = format(i, '#0' + str(M_ + 2) + 'b')
        s = s[::-1]
        s = s[:-2]
        s = list(s)
        x = [int(x) for x in s]
        x = np.array(x)
        if i == 0:
            binHadIdx = x
        else:
            binHadIdx = np.vstack((binHadIdx, x))

    binSeqIdx = np.zeros((N_, M_)).T

    for k in reversed(range(1, int(M_))):
        tmp = np.bitwise_xor(binHadIdx.T[k], binHadIdx.T[k - 1])
        binSeqIdx[k] = tmp

    tmp = np.power(2, np.arange(M_)[::-1])
    tmp = tmp.T
    SeqIdx = np.dot(binSeqIdx.T, tmp)

    return hadamardMatrix[SeqIdx.astype(int)]


def load_raw_measurement(dir_path, filename, file_number):
    """Load raw measurement vector from .mat file."""
    path = Path(dir_path) / f"{filename}{file_number}.mat"
    return np.asarray(loadmat(str(path))["I2"]).flatten()


def chop_chop(vector, normalize=True):
    """
    Extract differential measurements from interleaved pos/neg buckets.

    Args:
        vector: Raw measurement vector with interleaved [pos0, neg0, pos1, neg1, ...]
        normalize: If True, normalize by max(abs) as in original notebook

    Returns:
        Differential measurements: (pos - neg) / (pos + neg)
    """
    N = len(vector)
    n_measurements = N // 2
    I_chop = np.zeros(n_measurements)

    for i in range(n_measurements):
        pos = vector[i * 2]
        neg = vector[i * 2 + 1]
        # Avoid division by zero
        denom = pos + neg
        if abs(denom) > 1e-10:
            I_chop[i] = (pos - neg) / denom
        else:
            I_chop[i] = 0

    if normalize:
        max_v = np.max(np.abs(I_chop))
        if max_v > 1e-10:
            I_chop = I_chop / max_v

    return I_chop


def load_spi_measurements(dir_path, filename, n_iterations=10, normalize=True):
    """
    Load and average SPI measurements over multiple iterations.

    Returns:
        y: Averaged differential measurements
        raw_vectors: List of raw measurement vectors
    """
    measurements = []
    raw_vectors = []

    for i in range(1, n_iterations + 1):
        raw = load_raw_measurement(dir_path, filename, i)
        raw_vectors.append(raw)
        y = chop_chop(raw, normalize=normalize)
        measurements.append(y)

    y_avg = np.mean(measurements, axis=0)
    return y_avg, raw_vectors


def repair_border_outliers(img, n_sigma=20.0):
    """
    Inpaint only the border pixels that are statistical outliers.

    The Walsh transform leaves artifacts at a handful of degenerate border
    positions (the corners and the mid-band edges). Zeroing the whole 1-pixel
    frame -- as the notebook does for display -- removes 508 pixels to fix a
    handful, and that much pixel-domain surgery visibly moves the measurements.
    This repairs only the offending pixels, replacing each with the median of
    its valid 3x3 neighbours.

    Returns the repaired image and the number of pixels repaired.
    """
    img = img.copy()
    h, w = img.shape

    med = np.median(img)
    sigma = 1.4826 * np.median(np.abs(img - med))
    if sigma <= 0:
        return img, 0

    border = np.zeros((h, w), dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    bad = border & (np.abs(img - med) > n_sigma * sigma)

    for i, j in np.argwhere(bad):
        i0, i1 = max(0, i - 1), min(h, i + 2)
        j0, j1 = max(0, j - 1), min(w, j + 2)
        patch = img[i0:i1, j0:j1]
        mask = ~bad[i0:i1, j0:j1]
        img[i, j] = np.median(patch[mask]) if mask.any() else med

    return img, int(bad.sum())


def reconstruct_reference(raw, H_walsh, remove_offset=True, border='zero'):
    """
    Walsh reconstruction of the reference image, with background correction.

    The bucket signal carries a constant detector offset b: raw_k = c_k + b.
    Because sum_k H[i, k] equals N for i == 0 and 0 for every other row, that
    offset maps *entirely* onto pixel (0, 0) with gain N and leaves all other
    pixels untouched. In this data b ~ -0.075 (the same magnitude as the
    coefficients themselves), which puts ~-1200 on the corner pixel and makes
    the reference look blank once it is displayed or min/max normalized.

    Subtracting b in the coefficient domain removes the artifact exactly and
    leaves every other pixel bit-identical -- unlike masking it in the pixel
    domain, which discards good data and breaks the forward model.

    A few residual transform artifacts remain on the 1-pixel border (the
    degenerate Walsh positions: the opposite corner and the mid-band edges),
    which `border` masks as the notebook does.

    Args:
        raw: (N,) averaged Walsh coefficients
        H_walsh: (N, N) Walsh-Hadamard matrix
        remove_offset: Subtract the constant background offset
        border: 'repair' (inpaint only outlier border pixels), 'zero'
            (notebook), 'mean' (interior mean), or 'none'

    Returns:
        x: (128, 128) reference image
        offset: The subtracted offset b (0.0 if remove_offset is False)
        n_repaired: Number of border pixels repaired (only for 'repair')
    """
    N = H_walsh.shape[1]

    offset = 0.0
    if remove_offset:
        offset = float(raw.sum() / N)
        raw = raw - offset

    x = (H_walsh @ raw).reshape(128, 128).astype(np.float32)

    n_repaired = 0
    if border == 'repair':
        x, n_repaired = repair_border_outliers(x)
    elif border == 'zero':
        x = pad_borders(x, 0.0)
    elif border == 'mean':
        x = pad_borders(x, float(x[1:-1, 1:-1].mean()))
    elif border not in ('none', None):
        raise ValueError(f"Unknown border mode: {border!r}")

    return x, offset, n_repaired


def load_and_process_spi_data(dir_path, filename, H_walsh, n_iterations=10,
                              compression_ratio=1.0, indices=None,
                              remove_offset=True, border='zero', include_dc=True):
    """
    Load SPI data as in the notebook and simulate partial sampling.

    Measurement model (exact, since H is symmetric with H @ H = N I):
    - Reference:  x = H @ raw
    - Forward:    raw = H @ x / N,  so A = H_partial / N

    The reference is background-corrected (see `reconstruct_reference`), and the
    partial measurements are taken as A @ x so that y and x stay exactly
    consistent. The offset removal is a pure coefficient-domain shift, so this
    equals the measured raw[indices] up to the small border correction only --
    the caller reports that difference.

    Args:
        dir_path: Path to data directory
        filename: Base filename for measurements
        H_walsh: Full Walsh-Hadamard matrix (N x N) with entries {-1, 1}
        n_iterations: Number of measurement iterations to average
        compression_ratio: Fraction of measurements to use (0.0-1.0)
        indices: Available measurement-file indices (defaults to 1..n_iterations)
        remove_offset: Remove the constant background offset
        border: Border artifact handling ('repair', 'zero', 'mean', 'none')
        include_dc: Include the DC row. With the background removed this is
            safe, and it is what makes the image's mean level observable --
            every non-DC row of A sums to zero, so without it the constant
            component sits in the null space and no method can recover it.

    Returns:
        y: Partial measurements consistent with x_true
        x_true: Background-corrected reference image
        A: Partial measurement operator (H_partial / N)
        info: Dict with measurement indices, offset and the measured-vs-clean
            measurement discrepancy
    """
    N = H_walsh.shape[1]

    if indices is None:
        indices = list(range(1, n_iterations + 1))
    file_indices = list(indices)[:n_iterations]
    if not file_indices:
        raise FileNotFoundError(f"No measurement files found in {dir_path}")

    # Load and average raw measurements (as in notebook)
    raw_vectors = []
    for i in file_indices:
        raw = load_raw_measurement(dir_path, filename, i)
        raw_vectors.append(raw)
    raw_avg = np.mean(raw_vectors, axis=0).astype(np.float32)

    if raw_avg.shape[0] != N:
        raise ValueError(
            f"Measurement length {raw_avg.shape[0]} does not match operator size {N}. "
            f"Check that the data is 128x128 Hadamard."
        )

    # Background-corrected reference (ground truth)
    x_true, offset, n_repaired = reconstruct_reference(raw_avg, H_walsh, remove_offset, border)

    # Select subset of measurements for partial sampling
    # H_walsh: (N, N), with each row a flattened image_size x image_size
    # spatial Walsh/Hadamard pattern.
    image_size = int(np.sqrt(N))
    if image_size * image_size != N:
        raise ValueError("N must equal image_size**2.")

    # Requested measurement budget.
    m = max(1, min(int(compression_ratio * N), N - int(not include_dc)))

    # A complete k x k square contains k**2 patterns,
    # or k**2 - 1 when DC is excluded.
    k = min(image_size, int(np.sqrt(m + int(not include_dc))))

    if not include_dc and k < 2:
        raise ValueError(
            "A square subset excluding DC needs at least 3 measurements "
            "(a 2x2 square minus DC)."
        )

    # Reshape is a view when H_walsh is contiguous.
    patterns = H_walsh.reshape(N, image_size, image_size)

    # For separable Walsh patterns, any spatial row/column has the
    # same horizontal/vertical sign-change count, respectively.
    first_row = patterns[:, 0, :] > 0
    first_col = patterns[:, :, 0] > 0

    sx = np.count_nonzero(
        first_row[:, 1:] != first_row[:, :-1], axis=1
    )
    sy = np.count_nonzero(
        first_col[:, 1:] != first_col[:, :-1], axis=1
    )

    # Select the square: 0 <= sx < k and 0 <= sy < k (contiguous block in k-space).
    mask = (sx < k) & (sy < k)

    if not include_dc:
        mask &= (sx != 0) | (sy != 0)

    measurement_indices = np.flatnonzero(mask)

    # Optional: order the selected measurements by y, then x sequency.
    order = np.lexsort((sx[measurement_indices], sy[measurement_indices]))
    measurement_indices = measurement_indices[order]

    # Actual number of selected measurements.
    m = measurement_indices.size

    # Forward operator with per-row normalization
    # H_n = D @ H where D = diag(1/||row_i||)
    # This ensures A @ A^T = I (orthonormal rows)
    H_partial = H_walsh[measurement_indices, :].astype(np.float32)
    row_norms = np.linalg.norm(H_partial, axis=1, keepdims=True)
    A = H_partial / row_norms

    # Measurements must be scaled by same D: y_n = D @ y_raw
    # y_raw = H @ x, so y_n = D @ H @ x = A @ x
    y_raw = (H_partial @ x_true.flatten()).astype(np.float32)
    y = y_raw / row_norms.flatten()

    # De-offset measured values, scaled by same normalization
    y_measured_raw = (raw_avg[measurement_indices] - offset).astype(np.float32)
    y_measured = y_measured_raw / row_norms.flatten()
    y_shift = float(np.linalg.norm(y - y_measured) / (np.linalg.norm(y_measured) + 1e-10))

    info = {
        'measurement_indices': measurement_indices,
        'offset': offset,
        'y_measured': y_measured,
        'y_shift': y_shift,
        'n_repaired': n_repaired,
        'H_partial': H_partial,  # Unnormalized operator
        'y_raw': y_raw,          # Unnormalized measurements
        'row_norms': row_norms,  # Row normalization factors
    }

    return y, x_true, A, info


def backprojection_reconstruction(y, H, N=16384):
    """
    Backprojection reconstruction: x = H^T @ y / N.

    For Hadamard in {-1, 1}: H @ H^T = N * I
    So the pseudoinverse is H^T / N.
    """
    # H is m x n, H^T is n x m
    # For full Hadamard: H @ H^T = N * I, so H^+ = H^T / N
    x = H.T @ y / np.sqrt(N)
    return x.reshape(128, 128)


def pad_borders(img, pad_value=0):
    """Set border pixels to pad_value (as done in notebook)."""
    img = img.copy()
    img[0, :] = pad_value
    img[-1, :] = pad_value
    img[:, 0] = pad_value
    img[:, -1] = pad_value
    return img


def save_individual_images(all_results, compression_ratios, output_path, timestamp):
    """Save individual reconstruction images for later replotting."""
    from PIL import Image

    img_dir = output_path / f'images_{timestamp}'
    img_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name in all_results:
        dataset_dir = img_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Save ground truth
        gt = all_results[dataset_name]['ground_truth']
        gt_uint8 = (gt * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(gt_uint8, mode='L').save(dataset_dir / 'ground_truth.png')

        # Save reconstructions for each compression ratio and method
        for cr in compression_ratios:
            if cr not in all_results[dataset_name]:
                continue
            recons = all_results[dataset_name][cr]
            cr_str = f"{int(cr * 100):02d}pct"

            for method_name, recon in recons.items():
                if recon is None:
                    continue

                # Compute PSNR
                mse = np.mean((recon - gt) ** 2)
                psnr = 10 * np.log10(1.0 / (mse + 1e-10)) if mse > 0 else 100.0

                # Save image
                recon_uint8 = (recon * 255).clip(0, 255).astype(np.uint8)
                method_clean = method_name.lower().replace('.', '').replace(' ', '_')
                filename = f"{method_clean}_{cr_str}_psnr{psnr:.2f}.png"
                Image.fromarray(recon_uint8, mode='L').save(dataset_dir / filename)

    print(f"Saved individual images to: {img_dir}")


def compare_reconstructions(
    data_dir: str = None,
    output_dir: str = None,
    device: str = 'cuda',
    model_path: str = None,
    drunet_path: str = None,
    n_iterations: int = 10,
    num_steps: int = 200,
    n_samples: int = 10,
    compression_ratios: list = None,
    datasets=None,
    remove_offset: bool = True,
    border: str = 'repair',
    include_dc: bool = True,
):
    """Compare reconstruction methods on real SPI data with partial sampling."""

    # Default compression ratios
    if compression_ratios is None:
        compression_ratios = [0.1, 0.2, 0.3, 0.4, 0.5]

    # ---- Resolve filesystem layout -------------------------------------
    data_path = find_data_dir(data_dir)
    print(f"Data directory: {data_path}")

    if output_dir is None:
        output_path = PKG_DIR / 'results' / 'real_spi_comparison'
    else:
        output_path = Path(output_dir).expanduser()
        if not output_path.is_absolute():
            output_path = PKG_DIR / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_path}")

    if device.startswith('cuda') and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = 'cpu'

    # Datasets to process: auto-discovered unless explicitly given
    discovered = discover_datasets(data_path)
    if not discovered:
        raise FileNotFoundError(f"No measurement subdirectories found in {data_path}")
    if datasets:
        wanted = set(datasets)
        discovered = [d for d in discovered if d[0] in wanted]
        missing = wanted - {d[0] for d in discovered}
        if missing:
            print(f"Warning: requested datasets not found: {sorted(missing)}")
    print(f"Datasets: {[(d[0], d[1], len(d[2])) for d in discovered]}")
    print(f"Compression ratios: {[f'{cr:.0%}' for cr in compression_ratios]}")

    # ---- Build Walsh-Hadamard matrix (128x128 = 16384) ------------------
    print("Building Walsh-Hadamard matrix...")
    H_walsh = WalshMatrix(128).astype(np.float32)
    N = 128 * 128
    print(f"Full H shape: {H_walsh.shape}")

    # ---- Load PCam diffusion model (optional) --------------------------------
    pcam_model = None
    ckpt = find_diffusion_checkpoint(model_path)
    if ckpt is None:
        print("No PCam checkpoint found -> DDS (PCam) will be skipped.")
        print("  (pass --model_path to enable it)")
    else:
        print(f"Loading PCam diffusion model from {ckpt}...")
        try:
            pcam_model = DiffusionModelPCam.from_checkpoint(str(ckpt), device=device, use_ema=True)
            pcam_model.eval()
        except Exception as e:
            print(f"  Failed to load PCam model ({type(e).__name__}: {e}) -> skipping DDS (PCam).")
            pcam_model = None

    # ---- Load MNIST diffusion model --------------------------------
    mnist_model = None
    print("Loading MNIST diffusion model...")
    try:
        from oap.mnist_spi.diffusion import DiffusionReconstructor
        mnist_reconstructor = DiffusionReconstructor.load_or_train(
            image_size=32,
            num_timesteps=200,
            cache_dir="./models",
            device=device,
            force_retrain=False,
            dataset="mnist"
        )
        mnist_model = mnist_reconstructor.diffusion
        print(f"  Loaded MNIST model (32x32, {mnist_model.num_timesteps} timesteps)")
    except Exception as e:
        print(f"  Failed to load MNIST model: {e}")
        mnist_model = None

    # ---- Load DRUNet denoiser (optional) --------------------------------
    drunet_denoiser = None
    drunet_weights = find_drunet_weights(drunet_path)
    if drunet_weights is None:
        print("No DRUNet weights found -> DPIR will be skipped.")
        print("  (pass --drunet_path, or let deepinv populate the torch hub cache)")
    else:
        print(f"Loading DRUNet denoiser from {drunet_weights}...")
        try:
            drunet_denoiser = DRUNetDenoiser(device=device, pretrained_path=str(drunet_weights))
            drunet_denoiser.load_pretrained()
        except Exception as e:
            print(f"  Failed to load DRUNet ({type(e).__name__}: {e}) -> skipping DPIR.")
            drunet_denoiser = None

    # Collect all results: results[dataset_name][compression_ratio] = {...}
    all_results = {}

    for dataset_name, filename, file_indices in discovered:
        print(f"\n{'='*60}")
        print(f"Processing: {dataset_name}")
        print(f"{'='*60}")

        dir_path = data_path / dataset_name
        all_results[dataset_name] = {}

        # Load ground truth once (at highest compression ratio for full measurement info)
        n_use = min(n_iterations, len(file_indices))
        if n_use < n_iterations:
            print(f"  Only {n_use} measurement files available (requested {n_iterations})")

        # Get ground truth from full measurement set
        _, x_true_full, _, _ = load_and_process_spi_data(
            dir_path, filename, H_walsh, n_use, 1.0, indices=file_indices,
            remove_offset=remove_offset, border=border, include_dc=include_dc
        )
        # Normalize ground truth using interior min/max
        interior = x_true_full[1:-1, 1:-1]
        x_min, x_max = interior.min(), interior.max()
        x_true_norm = (x_true_full - x_min) / (x_max - x_min + 1e-10)
        x_true_norm = np.clip(x_true_norm, 0, 1)

        all_results[dataset_name]['ground_truth'] = x_true_norm
        all_results[dataset_name]['x_min'] = x_min
        all_results[dataset_name]['x_max'] = x_max

        for compression_ratio in compression_ratios:
            print(f"\n  --- Compression ratio: {compression_ratio:.0%} ---")

            y_np, x_true, A_np, spi_info = load_and_process_spi_data(
                dir_path, filename, H_walsh, n_use, compression_ratio, indices=file_indices,
                remove_offset=remove_offset, border=border, include_dc=include_dc
            )

            print(f"    Measurements: {y_np.shape[0]} ({compression_ratio:.1%} of {N})")

            # Convert to torch
            A_torch = torch.from_numpy(A_np).to(device)

            # Scale measurements consistently using the same normalization
            A_ones = A_np.sum(axis=1)
            y_scaled = (y_np - x_min * A_ones) / (x_max - x_min + 1e-10)

            # Backprojection (pseudoinverse)
            AAT = A_np @ A_np.T
            AAT_inv_y = np.linalg.solve(AAT, y_scaled)
            bp_recon = (A_np.T @ AAT_inv_y).reshape(128, 128)
            bp_recon_norm = optimal_scale_normalize(bp_recon, x_true_norm)
            print(f"    Backprojection done")

            # Get unnormalized operator and measurements for TV/DPIR/DDS/DPS
            H_partial = spi_info['H_partial']
            y_raw = spi_info['y_raw']

            # Total Variation reconstruction (using torch-based implementation)
            # Use unnormalized operator and measurements for TV
            try:
                tv_lambda = 0.0001  # Lower lambda for unnormalized operator
                y_tv_torch = torch.from_numpy(y_scaled.astype(np.float32)).to(device)
                A_tv_torch = torch.from_numpy(A_np.astype(np.float32)).to(device)
                tv_recon_t = tv_reconstruction_torch(y_tv_torch, A_tv_torch, image_size=128,
                                                     lambda_tv=tv_lambda, num_iters=100, show_progress=False)
                tv_recon = tv_recon_t.cpu().numpy()
                tv_recon_norm = optimal_scale_normalize(tv_recon, x_true_norm)
                print(f"    TV done (λ={tv_lambda:.2e}, unnormalized operator)")
            except Exception as e:
                print(f"    TV failed: {e}")
                import traceback
                traceback.print_exc()
                tv_recon_norm = None

            # Convert scaled measurements to torch for DPIR/DDS/DPS
            y_scaled_torch = torch.from_numpy(y_scaled.astype(np.float32)).to(device)

            recons = {'Backprojection': bp_recon_norm}
            if tv_recon_norm is not None:
                recons['TV'] = tv_recon_norm

            # DPIR reconstruction
            if drunet_denoiser is not None:
                try:
                    dpir_recon = dpir_reconstruction(
                        y_scaled_torch, A_torch, drunet_denoiser,
                        image_size=128, num_iters=50, lambda_reg=0.5, show_progress=False
                    )
                    dpir_np = dpir_recon.cpu().numpy()
                    recons['DPIR'] = optimal_scale_normalize(dpir_np, x_true_norm)
                    print(f"    DPIR done")
                except Exception as e:
                    print(f"    DPIR failed: {e}")

            # DDS with PCam prior
            if pcam_model is not None:
                try:
                    dds_recon = dds_reconstruction(
                        y_scaled_torch, A_torch, pcam_model,
                        image_size=128,
                        num_steps=num_steps,
                        show_progress=False
                    )
                    dds_np = dds_recon.cpu().numpy()
                    recons['DDS (PCam)'] = optimal_scale_normalize(dds_np, x_true_norm)
                    print(f"    DDS (PCam) done")
                except Exception as e:
                    print(f"    DDS (PCam) failed: {e}")

            # DDS with MNIST prior (32x32 model, upsample Tweedie before projection)
            if mnist_model is not None:
                try:
                    # MNIST model is 32x32, but we'll project at 128x128
                    mnist_size = 32
                    target_size = 128
                    m = A_np.shape[0]
                    from scipy.ndimage import zoom

                    # Custom DDS loop: diffusion at 32x32, projection at 128x128
                    sigma_y = 0.01
                    num_steps_mnist = min(num_steps, mnist_model.num_timesteps)

                    # Check if H has orthonormal rows for fast projection
                    H = A_torch
                    HHT_sample = H[:min(5, m), :] @ H[:min(5, m), :].T
                    is_row_orthonormal = torch.allclose(
                        HHT_sample, torch.eye(min(5, m), device=device), atol=1e-5
                    )

                    # Initialize x_t at 32x32 as pure noise
                    x_t_32 = torch.randn(mnist_size, mnist_size, device=device)

                    # Store final 128x128 result
                    final_proj_128 = None

                    # Get timesteps for MNIST model
                    timesteps = torch.linspace(
                        mnist_model.num_timesteps - 1, 0, num_steps_mnist,
                        dtype=torch.long, device=device
                    )

                    for i, t in enumerate(timesteps):
                        t_batch = t.unsqueeze(0)

                        # Predict x_0 (Tweedie estimate) at 32x32 using MNIST model
                        with torch.no_grad():
                            # MNIST model predicts noise
                            x_t_batch = x_t_32.unsqueeze(0).unsqueeze(0)
                            pred_noise = mnist_model.model(x_t_batch, t_batch.float())

                            # Use Tweedie formula to get x_0 prediction
                            sqrt_alpha = mnist_model.sqrt_alphas_cumprod[t]
                            sqrt_one_minus_alpha = mnist_model.sqrt_one_minus_alphas_cumprod[t]
                            x_0_pred_32 = (x_t_batch - sqrt_one_minus_alpha * pred_noise) / sqrt_alpha
                            x_0_pred_32 = torch.clamp(x_0_pred_32, -1, 1).squeeze()

                        # Upsample x_0 prediction to 128x128
                        x_0_pred_32_np = x_0_pred_32.cpu().numpy()
                        x_0_pred_128_np = zoom(x_0_pred_32_np, target_size/mnist_size, order=1)
                        x_0_pred_128 = torch.from_numpy(x_0_pred_128_np.astype(np.float32)).to(device)

                        # Project to measurement subspace at 128x128
                        x_0_flat_128 = x_0_pred_128.flatten()
                        residual = y_scaled_torch - H @ x_0_flat_128

                        if is_row_orthonormal:
                            # Direct projection when H has orthonormal rows
                            x_0_proj_flat_128 = x_0_flat_128 + H.T @ residual
                        else:
                            # Use CG if not orthonormal (shouldn't happen for normalized Hadamard)
                            def matvec(z):
                                return H @ (H.T @ z)

                            from scipy.sparse.linalg import cg as scipy_cg
                            residual_np = residual.cpu().numpy()
                            z_np, _ = scipy_cg(
                                lambda z: matvec(torch.from_numpy(z.astype(np.float32)).to(device)).cpu().numpy(),
                                residual_np, maxiter=20, atol=1e-5
                            )
                            z = torch.from_numpy(z_np.astype(np.float32)).to(device)
                            correction = H.T @ z
                            x_0_proj_flat_128 = x_0_flat_128 + correction

                        x_0_proj_128 = x_0_proj_flat_128.reshape(target_size, target_size)

                        # Store for potential use as final result
                        final_proj_128 = x_0_proj_128

                        # Downsample back to 32x32 for next diffusion step
                        x_0_proj_128_np = x_0_proj_128.cpu().numpy()
                        x_0_proj_32_np = zoom(x_0_proj_128_np, mnist_size/target_size, order=1)
                        x_0_proj_32 = torch.from_numpy(x_0_proj_32_np.astype(np.float32)).to(device)

                        # Add noise for next step (DDPM/DDIM sampling)
                        if i < len(timesteps) - 1:
                            t_next = timesteps[i + 1]
                            alpha_t = mnist_model.alphas_cumprod[t]
                            alpha_t_next = mnist_model.alphas_cumprod[t_next]

                            # DDIM-style update
                            sigma_t = sigma_y * torch.sqrt((1 - alpha_t_next) / (1 - alpha_t))
                            noise = torch.randn_like(x_t_32)

                            x_t_32 = torch.sqrt(alpha_t_next) * x_0_proj_32 + \
                                     torch.sqrt(1 - alpha_t_next - sigma_t**2) * \
                                     ((x_t_32 - torch.sqrt(alpha_t) * x_0_proj_32) / torch.sqrt(1 - alpha_t)) + \
                                     sigma_t * noise
                        else:
                            # Final step: use the upsampled projected x_0
                            x_t_32 = x_0_proj_32

                    # Use the final 128x128 projected result directly
                    # (Don't upsample from 32x32 - that loses measurement information!)
                    if final_proj_128 is not None:
                        final_128_np = final_proj_128.cpu().numpy()
                    else:
                        # Fallback: upsample from 32x32 (shouldn't happen)
                        final_32_np = x_t_32.cpu().numpy()
                        final_128_np = zoom(final_32_np, target_size/mnist_size, order=1)

                    recons['DDS (MNIST)'] = optimal_scale_normalize(final_128_np, x_true_norm)
                    print(f"    DDS (MNIST) done (hybrid 32x32 diffusion + 128x128 projection)")
                except Exception as e:
                    print(f"    DDS (MNIST) failed: {e}")
                    import traceback
                    traceback.print_exc()

            all_results[dataset_name][compression_ratio] = recons

            # ---- Save intermediate results after each CR ----------------------
            intermediate_pkl = output_path / 'reconstruction_results_intermediate.pkl'
            intermediate_data = {
                'all_results': all_results,
                'compression_ratios': compression_ratios,
                'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
                'status': 'in_progress',
            }
            with open(intermediate_pkl, 'wb') as f:
                pickle.dump(intermediate_data, f)
            print(f"    Saved intermediate results to: {intermediate_pkl}")

    # ---- Save final results to pickle for later figure regeneration -------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pkl_data = {
        'all_results': all_results,
        'compression_ratios': compression_ratios,
        'timestamp': timestamp,
        'status': 'completed',
    }
    pkl_path = output_path / f'reconstruction_results_{timestamp}.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(pkl_data, f)
    print(f"Saved final results to: {pkl_path}")

    # Remove intermediate file if it exists
    intermediate_pkl = output_path / 'reconstruction_results_intermediate.pkl'
    if intermediate_pkl.exists():
        intermediate_pkl.unlink()
        print(f"Removed intermediate file: {intermediate_pkl}")

    # ---- Save individual images for replotting ---------------------------
    save_individual_images(all_results, compression_ratios, output_path, timestamp)

    # ---- Create publication-ready figures --------------------------------
    # Figure settings for publication
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
    })

    # Determine available methods from the first dataset's first CR
    # Order: Backproj, Ridge, TV, DPIR, DPS, DDS (DDS last for publication)
    preferred_order = ['Backprojection', 'TV', 'DPIR', 'DDS (PCam)', 'DDS (MNIST)']
    first_ds = list(all_results.keys())[0]
    first_cr = compression_ratios[0]
    available_methods = set(all_results[first_ds][first_cr].keys())
    method_names = [m for m in preferred_order if m in available_methods]
    # Add any methods not in preferred order
    method_names += [m for m in all_results[first_ds][first_cr].keys() if m not in preferred_order]
    n_methods = len(method_names)
    n_crs = len(compression_ratios)

    # Create one figure per dataset: rows = compression ratios, cols = GT + methods
    for dataset_name in all_results:
        gt = all_results[dataset_name]['ground_truth']
        n_cols = 1 + n_methods  # GT + methods

        fig, axes = plt.subplots(
            n_crs, n_cols,
            figsize=(2.0 * n_cols, 2.2 * n_crs),
            gridspec_kw={'wspace': 0.05, 'hspace': 0.15}
        )
        if n_crs == 1:
            axes = axes[np.newaxis, :]

        for row_idx, cr in enumerate(compression_ratios):
            recons = all_results[dataset_name].get(cr, {})

            # Ground truth column
            ax = axes[row_idx, 0]
            ax.imshow(gt, cmap='gray', vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title('Ground Truth', fontweight='bold')
            ax.set_ylabel(f'{int(cr*100)}%', fontsize=11, fontweight='bold', rotation=0, labelpad=20, va='center')

            # Method columns
            for col_idx, method_name in enumerate(method_names):
                ax = axes[row_idx, col_idx + 1]
                if method_name in recons:
                    recon = recons[method_name]
                    ax.imshow(recon, cmap='gray', vmin=0, vmax=1)
                    # Compute PSNR and SSIM
                    mse = np.mean((recon - gt) ** 2)
                    psnr = 10 * np.log10(1.0 / (mse + 1e-10)) if mse > 0 else 100.0
                    ssim_val = structural_similarity(gt, recon, data_range=1.0)
                    # Add text annotation
                    ax.text(0.02, 0.98, f'PSNR: {psnr:.1f}\nSSIM: {ssim_val:.3f}',
                            transform=ax.transAxes, fontsize=7, va='top', ha='left',
                            color='white', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))
                else:
                    ax.imshow(np.zeros_like(gt), cmap='gray', vmin=0, vmax=1)
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(method_name, fontweight='bold')

        plt.tight_layout()

        fig_name = f'{dataset_name}_all_cr_{timestamp}.pdf'
        plt.savefig(output_path / fig_name, dpi=300, bbox_inches='tight')
        fig_name_png = f'{dataset_name}_all_cr_{timestamp}.png'
        plt.savefig(output_path / fig_name_png, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path / fig_name}")

    return all_results


def regenerate_figures(pkl_path, output_dir=None):
    """Regenerate publication figures from a saved pickle file."""
    with open(pkl_path, 'rb') as f:
        pkl_data = pickle.load(f)

    all_results = pkl_data['all_results']
    compression_ratios = pkl_data['compression_ratios']

    if output_dir is None:
        output_path = Path(pkl_path).parent
    else:
        output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Figure settings for publication
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'axes.labelsize': 10,
        'axes.titlesize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
    })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine available methods from the first dataset's first CR
    # Order: Backproj, Ridge, TV, DPIR, DPS, DDS (DDS last for publication)
    preferred_order = ['Backprojection', 'TV', 'DPIR', 'DDS (PCam)', 'DDS (MNIST)']
    first_ds = list(all_results.keys())[0]
    first_cr = compression_ratios[0]
    available_methods = set(all_results[first_ds][first_cr].keys())
    method_names = [m for m in preferred_order if m in available_methods]
    # Add any methods not in preferred order
    method_names += [m for m in all_results[first_ds][first_cr].keys() if m not in preferred_order]
    n_methods = len(method_names)
    n_crs = len(compression_ratios)

    # Create one figure per dataset
    for dataset_name in all_results:
        gt = all_results[dataset_name]['ground_truth']
        n_cols = 1 + n_methods

        fig, axes = plt.subplots(
            n_crs, n_cols,
            figsize=(2.0 * n_cols, 2.2 * n_crs),
            gridspec_kw={'wspace': 0.05, 'hspace': 0.15}
        )
        if n_crs == 1:
            axes = axes[np.newaxis, :]

        for row_idx, cr in enumerate(compression_ratios):
            recons = all_results[dataset_name].get(cr, {})

            ax = axes[row_idx, 0]
            ax.imshow(gt, cmap='gray', vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title('GT', fontweight='bold')
            ax.set_ylabel(f'{int(cr*100)}%', fontsize=11, fontweight='bold', rotation=0, labelpad=20, va='center')

            for col_idx, method_name in enumerate(method_names):
                ax = axes[row_idx, col_idx + 1]
                if method_name in recons:
                    recon = recons[method_name]
                    ax.imshow(recon, cmap='gray', vmin=0, vmax=1)
                    # Compute PSNR and SSIM
                    mse = np.mean((recon - gt) ** 2)
                    psnr = 10 * np.log10(1.0 / (mse + 1e-10)) if mse > 0 else 100.0
                    ssim_val = structural_similarity(gt, recon, data_range=1.0)
                    # Add text annotation at center bottom
                    ax.text(0.5, 0.02, f'{psnr:.1f} / {ssim_val:.3f}',
                            transform=ax.transAxes, fontsize=7, va='bottom', ha='center',
                            color='white', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6))
                else:
                    ax.imshow(np.zeros_like(gt), cmap='gray', vmin=0, vmax=1)
                    ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(method_name, fontweight='bold')

        plt.tight_layout()

        fig_name = f'{dataset_name}_all_cr_{timestamp}.pdf'
        plt.savefig(output_path / fig_name, dpi=300, bbox_inches='tight')
        fig_name_png = f'{dataset_name}_all_cr_{timestamp}.png'
        plt.savefig(output_path / fig_name_png, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path / fig_name}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description='Compare reconstruction methods on real SPI data')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='SPI data directory (default: auto-detect 2024-10-29)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: <pkg>/results/real_spi_comparison)')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--model_path', type=str, default=None,
                        help='PCam diffusion checkpoint (default: auto-detect; DDS/DPS skipped if absent)')
    parser.add_argument('--drunet_path', type=str, default=None,
                        help='DRUNet grayscale weights (default: auto-detect; DPIR skipped if absent)')
    parser.add_argument('--datasets', type=str, nargs='*', default=None,
                        help='Subset of dataset directory names to process (default: all found)')
    parser.add_argument('--n_iterations', type=int, default=10, help='Number of measurement iterations to average')
    parser.add_argument('--num_steps', type=int, default=200, help='Diffusion steps (default: 200)')
    parser.add_argument('--n_samples', type=int, default=10, help='Posterior samples')
    parser.add_argument('--compression_ratios', type=float, nargs='*', default=None,
                        help='Compression ratios to test (default: 0.1 0.2 0.3 0.4 0.5)')
    parser.add_argument('--border', type=str, default='repair',
                        choices=['repair', 'zero', 'mean', 'none'],
                        help="Border artifact handling ('repair' = inpaint outliers, 'zero' = notebook)")
    parser.add_argument('--keep_offset', action='store_true',
                        help='Do NOT remove the constant background offset (reproduces the old behaviour)')
    parser.add_argument('--no_dc', action='store_true',
                        help='Exclude the DC measurement row (leaves the mean level unobservable)')
    parser.add_argument('--from_pkl', type=str, default=None,
                        help='Regenerate figures from a saved pickle file (skips reconstruction)')

    args = parser.parse_args()

    if args.from_pkl:
        regenerate_figures(args.from_pkl, args.output_dir)
    else:
        compare_reconstructions(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=args.device,
            model_path=args.model_path,
            drunet_path=args.drunet_path,
            n_iterations=args.n_iterations,
            num_steps=args.num_steps,
            n_samples=args.n_samples,
            compression_ratios=args.compression_ratios,
            datasets=args.datasets,
            remove_offset=not args.keep_offset,
            border=args.border,
            include_dc=not args.no_dc,
        )


if __name__ == '__main__':
    main()
