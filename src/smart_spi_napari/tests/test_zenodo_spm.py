#!/usr/bin/env python3
"""
Test reconstruction on real SPM data from Zenodo.

This script loads real single-pixel microscope measurements from UJI,
reconstructs using Hadamard transform, and compares with diffusion prior (DDS).

Data: 64×64 Hadamard patterns, 73 intensity levels, 10 repeated measurements.

Usage:
    # Backprojection only (no trained model needed)
    python -m oap.pcam.test_zenodo_spm --intensity_idx 36 --ratio 0.3

    # With diffusion prior (requires trained model)
    python -m oap.pcam.test_zenodo_spm --intensity_idx 36 --ratio 0.3 --model_path models/pcam/best_model.pt

    # With averaged measurements (reduces noise)
    python -m oap.pcam.test_zenodo_spm --intensity_idx 0 --ratio 0.3 --model_path models/pcam/best_model.pt --average

    # With weighted DDS (uses per-pattern noise estimates from repeated measurements)
    python -m oap.pcam.test_zenodo_spm --intensity_idx 0 --ratio 0.3 --model_path models/pcam/best_model.pt --weighted

    # Train 64x64 model first
    python -m oap.pcam.train_spm_diffusion --epochs 100
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
from pathlib import Path
from datetime import datetime
import argparse
from tqdm import tqdm
from typing import Optional, Tuple, Union


def match_contrast(
    img: Union[np.ndarray, torch.Tensor],
    ref: Union[np.ndarray, torch.Tensor],
    method: str = 'histogram'
) -> Union[np.ndarray, torch.Tensor]:
    """
    Match contrast of img to reference.

    Args:
        img: Image to adjust
        ref: Reference image (target statistics)
        method: 'histogram' (match mean/std) or 'minmax' (match range)

    Returns:
        Contrast-corrected image (same type as input)
    """
    is_tensor = isinstance(img, torch.Tensor)
    if is_tensor:
        device = img.device
        img_np = img.cpu().numpy()
        ref_np = ref.cpu().numpy() if isinstance(ref, torch.Tensor) else ref
    else:
        img_np = img
        ref_np = ref

    if method == 'histogram':
        # Match mean and std
        img_norm = (img_np - img_np.mean()) / (img_np.std() + 1e-8)
        result = img_norm * ref_np.std() + ref_np.mean()
    elif method == 'minmax':
        # Match min/max range
        img_norm = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        result = img_norm * (ref_np.max() - ref_np.min()) + ref_np.min()
    else:
        raise ValueError(f"Unknown method: {method}")

    result = np.clip(result, 0, 1)

    if is_tensor:
        return torch.from_numpy(result.astype(np.float32)).to(device)
    return result.astype(np.float32)


# Publication-quality figure settings
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.titlesize': 16,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})


class HadamardSPI64:
    """
    Hadamard SPI operator for 64×64 images.

    Designed for Zenodo SPM data compatibility.
    """

    def __init__(self, device: str = 'cuda', normalize: bool = True):
        self.image_size = 64
        self.image_dim = 4096  # 64 * 64
        self.device = device
        self.normalize = normalize
        self.n_patterns = self.image_dim

        print(f"Generating 4096×4096 Hadamard matrix for 64×64 images...")
        H_np = hadamard(self.image_dim).astype(np.float32)

        if normalize:
            H_np = H_np / np.sqrt(self.image_dim)

        self.H_cpu = torch.from_numpy(H_np)
        self.sequency_order = self._compute_sequency_order()

    def _compute_sequency_order(self) -> torch.Tensor:
        """Compute sequency ordering (number of sign changes)."""
        H_signs = (self.H_cpu > 0).float()
        sign_changes = torch.abs(H_signs[:, 1:] - H_signs[:, :-1]).sum(dim=1)
        return torch.argsort(sign_changes, stable=True)

    def get_sequency_indices(self, num_measurements: int) -> torch.Tensor:
        """Get first num_measurements indices in sequency order."""
        return self.sequency_order[:num_measurements].to(self.device)

    def get_patterns(self, indices: torch.Tensor) -> torch.Tensor:
        """Get Hadamard patterns for given indices."""
        indices_cpu = indices.cpu()
        patterns = self.H_cpu[indices_cpu]
        return patterns.to(device=self.device, dtype=torch.float32)

    def measure(self, image: torch.Tensor, indices: torch.Tensor, sigma: float = 0.0) -> torch.Tensor:
        """Take measurements."""
        if image.dim() == 2:
            image = image.flatten()
        patterns = self.get_patterns(indices)
        measurements = patterns @ image.to(self.device)
        if sigma > 0:
            measurements = measurements + torch.randn_like(measurements) * sigma
        return measurements


def load_spm_data(data_dir: str, measurement_idx: int = 0, average_measurements: bool = False, num_measurements: int = 10):
    """
    Load real SPM measurement data.

    Args:
        data_dir: Path to dataset directory
        measurement_idx: Single measurement index (if not averaging)
        average_measurements: If True, average across all available measurements
        num_measurements: Number of measurements to average (default 10)

    Returns:
        (num_intensities, 8192) measurement data
    """
    if average_measurements:
        # Load and average multiple measurements to reduce noise
        data_list = []
        for idx in range(num_measurements):
            filepath = f"{data_dir}/measurement_{idx}.npy"
            if Path(filepath).exists():
                data_list.append(np.load(filepath))
            else:
                print(f"Warning: {filepath} not found, skipping")

        if len(data_list) == 0:
            raise FileNotFoundError(f"No measurement files found in {data_dir}")

        print(f"Averaging {len(data_list)} measurements...")
        data = np.mean(data_list, axis=0)
    else:
        data = np.load(f"{data_dir}/measurement_{measurement_idx}.npy")

    return data


def load_spm_data_with_stats(data_dir: str, num_measurements: int = 10):
    """
    Load all repeated SPM measurements and compute statistics.

    Returns mean, std, and the number of repetitions for use in
    weighted/reliable DDS reconstruction.

    Args:
        data_dir: Path to dataset directory
        num_measurements: Number of measurements to load

    Returns:
        mean_data: (num_intensities, 8192) averaged measurements
        std_data: (num_intensities, 8192) std across repetitions
        n_reps: Number of repetitions actually loaded
    """
    data_list = []
    for idx in range(num_measurements):
        filepath = f"{data_dir}/measurement_{idx}.npy"
        if Path(filepath).exists():
            data_list.append(np.load(filepath))

    if len(data_list) == 0:
        raise FileNotFoundError(f"No measurement files found in {data_dir}")

    n_reps = len(data_list)
    data_stack = np.stack(data_list, axis=0)  # (K, num_intensities, 8192)

    mean_data = np.mean(data_stack, axis=0)
    std_data = np.std(data_stack, axis=0)

    # Estimated noise of averaged measurements: std / sqrt(K)
    noise_estimate = std_data / np.sqrt(n_reps)

    print(f"Loaded {n_reps} measurements. Mean noise estimate: {noise_estimate.mean():.4f}")

    return mean_data, std_data, noise_estimate, n_reps


def get_weighted_measurements(
    data_dir: str,
    intensity_idx: int,
    sampling_ratio: float,
    num_measurements: int = 10,
    n: int = 64,
    use_sequency: bool = True,
    device: str = 'cuda'
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Get averaged measurements with inverse-variance weights.

    Uses repeated measurements to estimate per-pattern noise and computes
    precision weights (1/variance) for weighted reconstruction.

    Args:
        data_dir: Path to dataset directory
        intensity_idx: Which intensity level
        sampling_ratio: Fraction of patterns to use
        num_measurements: Number of repetitions to load
        n: Image size (64)
        use_sequency: Use sequency ordering
        device: Torch device

    Returns:
        y: (m,) averaged measurements
        H: (m, n²) measurement matrix
        weights: (m,) precision weights (1/variance, higher = more reliable)
        indices: Pattern indices used
    """
    # Load all measurements and statistics
    mean_data, std_data, noise_estimate, n_reps = load_spm_data_with_stats(
        data_dir, num_measurements
    )

    H_full = hadamard(n * n).astype(np.float32)

    # Compute sequency order
    if use_sequency:
        H_signs = (H_full > 0).astype(float)
        sign_changes = np.abs(np.diff(H_signs, axis=1)).sum(axis=1)
        sequency_order = np.argsort(sign_changes)
    else:
        sequency_order = np.arange(n * n)

    # Select patterns
    num_patterns = int(sampling_ratio * n * n)
    indices = sequency_order[:num_patterns]

    # Extract positive and negative for the intensity level
    pos_mean = mean_data[intensity_idx, 0::2]  # 4096 positive
    neg_mean = mean_data[intensity_idx, 1::2]  # 4096 negative

    pos_std = std_data[intensity_idx, 0::2]
    neg_std = std_data[intensity_idx, 1::2]

    # Hadamard coefficients (averaged)
    coeffs_mean = pos_mean - neg_mean

    # DC removal: subtract mean to match reference reconstruction
    # This is critical for proper reconstruction!
    coeffs_mean = coeffs_mean - coeffs_mean.mean()

    # Variance of difference: Var(pos - neg) = Var(pos) + Var(neg)
    # (assuming independence)
    coeffs_var = pos_std**2 + neg_std**2 + 1e-8  # small eps for numerical stability

    # Variance of the averaged coefficient
    coeffs_var_avg = coeffs_var / n_reps

    # Precision weights (inverse variance)
    precision = 1.0 / coeffs_var_avg

    # Subsampled
    y = coeffs_mean[indices]
    weights = precision[indices]
    H = H_full[indices] / np.sqrt(n * n)  # Normalize

    # Convert to torch
    y_torch = torch.from_numpy(y.astype(np.float32)).to(device)
    H_torch = torch.from_numpy(H.astype(np.float32)).to(device)
    weights_torch = torch.from_numpy(weights.astype(np.float32)).to(device)

    print(f"Pattern weights: min={weights.min():.2e}, max={weights.max():.2e}, "
          f"ratio={weights.max()/weights.min():.1f}")

    return y_torch, H_torch, weights_torch, indices


def get_all_repeated_measurements(
    data_dir: str,
    intensity_idx: int,
    sampling_ratio: float,
    num_measurements: int = 10,
    n: int = 64,
    use_sequency: bool = True,
    device: str = 'cuda'
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """
    Get all repeated measurements (not averaged) with per-pattern weights.

    Keeps all K repetitions separate for weighted fusion during DDS.

    Args:
        data_dir: Path to dataset directory
        intensity_idx: Which intensity level
        sampling_ratio: Fraction of patterns to use
        num_measurements: Number of repetitions to load
        n: Image size (64)
        use_sequency: Use sequency ordering
        device: Torch device

    Returns:
        y_all: (K, m) measurements for each repetition
        H: (m, n²) measurement matrix (same for all repetitions)
        weights: (m,) precision weights (1/variance across repetitions)
        indices: Pattern indices used
    """
    # Load all measurement files
    data_list = []
    for idx in range(num_measurements):
        filepath = f"{data_dir}/measurement_{idx}.npy"
        if Path(filepath).exists():
            data_list.append(np.load(filepath))

    if len(data_list) == 0:
        raise FileNotFoundError(f"No measurement files found in {data_dir}")

    K = len(data_list)  # Number of repetitions
    data_stack = np.stack(data_list, axis=0)  # (K, num_intensities, 8192)

    H_full = hadamard(n * n).astype(np.float32)

    # Compute sequency order
    if use_sequency:
        H_signs = (H_full > 0).astype(float)
        sign_changes = np.abs(np.diff(H_signs, axis=1)).sum(axis=1)
        sequency_order = np.argsort(sign_changes)
    else:
        sequency_order = np.arange(n * n)

    # Select patterns
    num_patterns = int(sampling_ratio * n * n)
    indices = sequency_order[:num_patterns]

    # Extract Hadamard coefficients for all repetitions
    # Shape: (K, m)
    coeffs_all = []
    for k in range(K):
        pos = data_stack[k, intensity_idx, 0::2]  # 4096 positive
        neg = data_stack[k, intensity_idx, 1::2]  # 4096 negative
        coeffs = pos - neg
        # DC removal: subtract mean to match reference reconstruction
        coeffs = coeffs - coeffs.mean()
        coeffs_all.append(coeffs[indices])

    y_all = np.stack(coeffs_all, axis=0)  # (K, m)

    # Compute variance across repetitions for each pattern
    coeffs_var = np.var(y_all, axis=0) + 1e-8  # (m,)
    precision = 1.0 / coeffs_var  # (m,)

    # Measurement matrix
    H = H_full[indices] / np.sqrt(n * n)  # Normalize

    # Convert to torch
    y_all_torch = torch.from_numpy(y_all.astype(np.float32)).to(device)
    H_torch = torch.from_numpy(H.astype(np.float32)).to(device)
    weights_torch = torch.from_numpy(precision.astype(np.float32)).to(device)

    print(f"Loaded {K} repetitions, {num_patterns} patterns each")
    print(f"Pattern weights: min={precision.min():.2e}, max={precision.max():.2e}, "
          f"ratio={precision.max()/precision.min():.1f}")

    return y_all_torch, H_torch, weights_torch, indices


def dds_reconstruction_64(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    sigma_y: float = 0.01,
    num_steps: int = 100,
    cg_iters: int = 20,
    show_progress: bool = True,
    contrast_correction: bool = False,
    reference: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    DDS/DDNM-style reconstruction for 64×64 images using native 64×64 model.

    Uses range-null space decomposition with diffusion prior.

    Args:
        y: (m,) measurements
        H: (m, 4096) measurement matrix
        diffusion_model: Trained DiffusionModel64
        sigma_y: Measurement noise level
        num_steps: Diffusion sampling steps
        cg_iters: CG iterations for projection
        show_progress: Show progress bar
        contrast_correction: Apply histogram-based contrast matching to reference
        reference: Reference image for contrast matching (required if contrast_correction=True)

    Returns:
        (64, 64) reconstructed image
    """
    device = y.device
    model = diffusion_model
    image_size = 64
    n = image_size * image_size
    m = H.shape[0]

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    def project_to_measurement(x_flat, y_target):
        """Project x to satisfy Hx = y using CG.

        Note: Both y and Hx are centered to handle DC removal consistently.
        """
        Hx = H @ x_flat
        # Center both sides to handle DC removal consistently
        residual = (y_target - y_target.mean()) - (Hx - Hx.mean())

        def matvec(z):
            return H @ (H.T @ z)

        z = torch.zeros(m, device=device)
        r = residual - matvec(z)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            alpha = rsold / ((p * Ap).sum() + 1e-10)
            z = z + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew

        return x_flat + H.T @ z

    # Initialize from noise
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DDS sampling")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and project
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()
        x_0_corrected = project_to_measurement(x_0_flat, y)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(image_size, image_size)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(0).unsqueeze(0)

        # Re-noise
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]
            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Apply contrast correction if enabled
    if contrast_correction and reference is not None:
        x_out = match_contrast(x_out, reference, method='histogram')

    return x_out


def dds_reconstruction_weighted(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    weights: Optional[torch.Tensor] = None,
    num_steps: int = 100,
    cg_iters: int = 20,
    show_progress: bool = True,
    contrast_correction: bool = False,
    reference: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    DDS reconstruction with weighted projection for 64×64 images.

    Uses inverse-variance weighting in the CG projection step to give
    more weight to reliable measurements (lower noise).

    Args:
        y: (m,) measurements
        H: (m, 4096) measurement matrix
        diffusion_model: Trained DiffusionModel64
        weights: (m,) precision weights = 1/variance (higher = more reliable)
                 If None, uses uniform weights
        num_steps: Diffusion sampling steps
        cg_iters: CG iterations for projection
        show_progress: Show progress bar
        contrast_correction: Apply histogram-based contrast matching to reference
        reference: Reference image for contrast matching (required if contrast_correction=True)

    Returns:
        (64, 64) reconstructed image
    """
    device = y.device
    model = diffusion_model
    image_size = 64
    n = image_size * image_size
    m = H.shape[0]

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Default to uniform weights
    if weights is None:
        weights = torch.ones(m, device=device)

    # Normalize weights to avoid numerical issues
    weights = weights / weights.mean()

    def weighted_project(x_flat, y_target):
        """
        Project x to satisfy weighted least squares: min ||W^{1/2}(y - H(x+delta))||^2.

        Normal equations: H^T W H delta = H^T W (y - Hx)

        Note: Both y and Hx are centered to handle DC removal consistently.
        """
        Hx = H @ x_flat
        # Center both sides to handle DC removal consistently
        residual = (y_target - y_target.mean()) - (Hx - Hx.mean())  # (m,)

        # Weighted normal equations: H^T W H delta = H^T W residual
        def matvec(delta):
            """Compute (H^T W H) @ delta"""
            Hdelta = H @ delta  # (m,)
            wHdelta = weights * Hdelta  # (m,)
            return H.T @ wHdelta  # (n,)

        # Right-hand side
        rhs = H.T @ (weights * residual)  # (n,)

        # CG to solve for delta
        delta = torch.zeros(n, device=device)
        r = rhs - matvec(delta)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            pAp = (p * Ap).sum()
            if pAp < 1e-12:
                break
            alpha = rsold / (pAp + 1e-10)
            delta = delta + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / (rsold + 1e-10)) * p
            rsold = rsnew

        return x_flat + delta

    # Initialize from noise
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DDS (weighted)")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and project
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()
        x_0_corrected = weighted_project(x_0_flat, y)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(image_size, image_size)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(0).unsqueeze(0)

        # Re-noise
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]
            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Apply contrast correction if enabled
    if contrast_correction and reference is not None:
        x_out = match_contrast(x_out, reference, method='histogram')

    return x_out


def dds_reconstruction_fused(
    y_all: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    weights: Optional[torch.Tensor] = None,
    num_steps: int = 100,
    cg_iters: int = 20,
    show_progress: bool = True,
    contrast_correction: bool = False,
    reference: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    DDS reconstruction with weighted fusion of all K repeated measurements.

    Instead of pre-averaging the measurements, this fuses all K observations
    with per-pattern weights during the CG projection step.

    The measurement model is: y^(k) = H @ x + noise^(k) for k = 1, ..., K
    We want to find x that minimizes: sum_i w_i * sum_k (y_i^(k) - H_i @ x)^2

    This is equivalent to using the weighted mean of all observations.

    Args:
        y_all: (K, m) measurements from K repetitions
        H: (m, 4096) measurement matrix (same for all repetitions)
        diffusion_model: Trained DiffusionModel64
        weights: (m,) precision weights = 1/variance (higher = more reliable)
                 If None, uses uniform weights
        num_steps: Diffusion sampling steps
        cg_iters: CG iterations for projection
        show_progress: Show progress bar
        contrast_correction: Apply histogram-based contrast matching to reference
        reference: Reference image for contrast matching (required if contrast_correction=True)

    Returns:
        (64, 64) reconstructed image
    """
    device = y_all.device
    model = diffusion_model
    image_size = 64
    n = image_size * image_size
    K, m = y_all.shape

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Default to uniform weights
    if weights is None:
        weights = torch.ones(m, device=device)

    # Normalize weights to sum to K (so total weight equals number of observations)
    weights = weights * (K / weights.sum()) * m

    def fused_project(x_flat, y_all_target):
        """
        Project x to satisfy weighted least squares over all K observations.

        Uses the mean of K observations and weights by inverse variance.
        Normal equations: H^T W H delta = H^T W (y_mean - Hx)

        Note: Both y and Hx are centered to handle DC removal consistently.
        """
        # Use mean of all K observations
        y_mean = y_all_target.mean(dim=0)  # (m,)
        Hx = H @ x_flat
        # Center both sides to handle DC removal consistently
        residual = (y_mean - y_mean.mean()) - (Hx - Hx.mean())  # (m,)

        # Weighted normal equations: H^T W H delta = H^T W residual
        def matvec(delta):
            """Compute (H^T W H) @ delta"""
            Hdelta = H @ delta  # (m,)
            wHdelta = weights * Hdelta  # (m,)
            return H.T @ wHdelta  # (n,)

        # Right-hand side
        rhs = H.T @ (weights * residual)  # (n,)

        # CG to solve for delta
        delta = torch.zeros(n, device=device)
        r = rhs - matvec(delta)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            pAp = (p * Ap).sum()
            if pAp < 1e-12:
                break
            alpha = rsold / (pAp + 1e-10)
            delta = delta + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / (rsold + 1e-10)) * p
            rsold = rsnew

        return x_flat + delta

    # Initialize from noise
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DDS (fused)")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and project using all observations
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()
        x_0_corrected = fused_project(x_0_flat, y_all)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(image_size, image_size)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(0).unsqueeze(0)

        # Re-noise
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]
            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Apply contrast correction if enabled
    if contrast_correction and reference is not None:
        x_out = match_contrast(x_out, reference, method='histogram')

    return x_out


def dds_reconstruction_upsampled(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    weights: Optional[torch.Tensor] = None,
    num_steps: int = 100,
    cg_iters: int = 20,
    show_progress: bool = True,
    contrast_correction: bool = False,
    reference: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    DDS reconstruction for 64×64 SPM data using 128×128 PatchCamelyon model.

    Strategy:
    1. Upsample the measurement operator H from 64×64 to 128×128
    2. Run DDS at 128×128 resolution with the PCam prior
    3. Downsample the result back to 64×64

    The upsampled measurement operator is: H_up = H @ downsample_matrix
    where downsample_matrix converts 128×128 images to 64×64.

    Args:
        y: (m,) measurements (from 64×64 Hadamard patterns)
        H: (m, 4096) measurement matrix (64×64 normalized Hadamard rows)
        diffusion_model: Trained DiffusionModelPCam (128×128)
        weights: (m,) precision weights = 1/variance (higher = more reliable)
                 If None, uses uniform weights
        num_steps: Diffusion sampling steps
        cg_iters: CG iterations for projection
        show_progress: Show progress bar
        contrast_correction: Apply histogram-based contrast matching to reference
        reference: Reference image for contrast matching (required if contrast_correction=True)

    Returns:
        (64, 64) reconstructed image (downsampled from 128×128 DDS result)
    """
    device = y.device
    model = diffusion_model
    m = H.shape[0]

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Default to uniform weights
    if weights is None:
        w = torch.ones(m, device=device)
    else:
        w = weights.to(device)
    # Normalize weights
    w = w / w.mean()

    # Create downsampling operator: 128×128 -> 64×64 (average pooling)
    # D: (4096, 16384) matrix that averages 2×2 blocks
    def downsample_128_to_64(x_128: torch.Tensor) -> torch.Tensor:
        """Downsample 128×128 to 64×64 using average pooling."""
        if x_128.dim() == 1:
            x_128 = x_128.reshape(128, 128)
        x_64 = F.avg_pool2d(x_128.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)
        return x_64.squeeze().flatten()

    def upsample_64_to_128(x_64: torch.Tensor) -> torch.Tensor:
        """Upsample 64×64 to 128×128 using bilinear interpolation."""
        if x_64.dim() == 1:
            x_64 = x_64.reshape(64, 64)
        x_128 = F.interpolate(x_64.unsqueeze(0).unsqueeze(0), size=(128, 128), mode='bilinear', align_corners=False)
        return x_128.squeeze().flatten()

    # The effective measurement at 128×128: y = H @ D @ x_128
    # where D is the downsampling operator
    # Weighted projection: minimize ||W^{1/2}(y - H @ D @ x_128)||^2
    def project_to_measurement_128(x_128_flat, y_target):
        """
        Project 128×128 image to match 64×64 measurements with weighting.

        Normal equations: H^T W H delta = H^T W (y - H @ downsample(x))
        We solve for delta in 64×64 space, then upsample.

        Note: Both y and Hx are centered to handle DC removal consistently.
        """
        # Downsample x_128 to 64×64
        x_64 = downsample_128_to_64(x_128_flat)

        # Compute residual at 64×64 level
        Hx = H @ x_64
        # Center both sides to handle DC removal consistently
        residual = (y_target - y_target.mean()) - (Hx - Hx.mean())  # (m,)
        n = 64 * 64

        # Weighted normal equations: H^T W H delta = H^T W residual
        def matvec(delta):
            """Compute (H^T W H) @ delta"""
            Hdelta = H @ delta  # (m,)
            wHdelta = w * Hdelta  # (m,)
            return H.T @ wHdelta  # (n,)

        # Right-hand side
        rhs = H.T @ (w * residual)  # (n,)

        # CG to solve for delta
        delta = torch.zeros(n, device=device)
        r = rhs - matvec(delta)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            pAp = (p * Ap).sum()
            if pAp < 1e-12:
                break
            alpha = rsold / (pAp + 1e-10)
            delta = delta + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / (rsold + 1e-10)) * p
            rsold = rsnew

        # Upsample correction to 128×128
        correction_128 = upsample_64_to_128(delta)

        return x_128_flat + correction_128

    # Initialize from noise at 128×128
    x_t = torch.randn(1, 1, 128, 128, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DDS (128×128 prior)")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and project at 128×128
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()
        x_0_corrected = project_to_measurement_128(x_0_flat, y)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(128, 128)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(0).unsqueeze(0)

        # Re-noise
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]
            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    # Final result at 128×128
    x_128 = (x_t.squeeze() + 1) / 2
    x_128 = x_128.clamp(0, 1)

    # Downsample to 64×64 for comparison
    x_64 = F.avg_pool2d(x_128.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)
    x_64 = x_64.squeeze()

    # Apply contrast correction if enabled
    if contrast_correction and reference is not None:
        x_64 = match_contrast(x_64, reference, method='histogram')

    return x_64


def dds_reconstruction_fused_upsampled(
    y_all: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    weights: Optional[torch.Tensor] = None,
    num_steps: int = 100,
    cg_iters: int = 20,
    show_progress: bool = True,
    contrast_correction: bool = False,
    reference: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    DDS reconstruction with weighted fusion using 128×128 PCam model.

    Uses all K repeated measurements with per-pattern weighting,
    running diffusion at 128×128 and downsampling to 64×64 for measurement matching.

    Args:
        y_all: (K, m) measurements from K repetitions
        H: (m, 4096) measurement matrix (64×64 normalized Hadamard rows)
        diffusion_model: Trained DiffusionModelPCam (128×128)
        weights: (m,) precision weights = 1/variance
        num_steps: Diffusion sampling steps
        cg_iters: CG iterations for projection
        show_progress: Show progress bar
        contrast_correction: Apply histogram-based contrast matching to reference
        reference: Reference image for contrast matching (required if contrast_correction=True)

    Returns:
        (64, 64) reconstructed image
    """
    device = y_all.device
    model = diffusion_model
    K, m = y_all.shape

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Default to uniform weights
    if weights is None:
        w = torch.ones(m, device=device)
    else:
        w = weights.to(device)

    # Normalize weights
    w = w / w.mean()

    def downsample_128_to_64(x_128: torch.Tensor) -> torch.Tensor:
        if x_128.dim() == 1:
            x_128 = x_128.reshape(128, 128)
        x_64 = F.avg_pool2d(x_128.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)
        return x_64.squeeze().flatten()

    def upsample_64_to_128(x_64: torch.Tensor) -> torch.Tensor:
        if x_64.dim() == 1:
            x_64 = x_64.reshape(64, 64)
        x_128 = F.interpolate(x_64.unsqueeze(0).unsqueeze(0), size=(128, 128),
                              mode='bilinear', align_corners=False)
        return x_128.squeeze().flatten()

    def fused_project_128(x_128_flat, y_all_target):
        """
        Project 128×128 image using weighted fusion of all observations.

        For weighted least squares: min_delta ||W^{1/2}(y - H(x + delta))||^2
        Normal equations: H^T W H delta = H^T W (y - Hx)

        We solve in the image space (64×64) then upsample correction.

        Note: Both y and Hx are centered to handle DC removal consistently.
        """
        # Downsample to 64×64
        x_64 = downsample_128_to_64(x_128_flat)

        # Compute weighted residual using mean of all observations
        y_mean = y_all_target.mean(dim=0)  # (m,)
        Hx = H @ x_64
        # Center both sides to handle DC removal consistently
        residual = (y_mean - y_mean.mean()) - (Hx - Hx.mean())  # (m,)

        # Weighted normal equations: H^T W H delta = H^T W residual
        # We solve for delta (64×64 image correction)
        n = 64 * 64

        def matvec(delta):
            """Compute (H^T W H) @ delta"""
            Hdelta = H @ delta  # (m,)
            wHdelta = w * Hdelta  # (m,)
            return H.T @ wHdelta  # (n,)

        # Right-hand side: H^T W residual
        rhs = H.T @ (w * residual)  # (n,)

        # CG to solve for delta
        delta = torch.zeros(n, device=device)
        r = rhs - matvec(delta)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            pAp = (p * Ap).sum()
            if pAp < 1e-12:
                break
            alpha = rsold / (pAp + 1e-10)
            delta = delta + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / (rsold + 1e-10)) * p
            rsold = rsnew

        # Upsample correction to 128×128
        correction_128 = upsample_64_to_128(delta)

        return x_128_flat + correction_128

    # Initialize from noise at 128×128
    x_t = torch.randn(1, 1, 128, 128, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DDS fused (128×128)")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and project at 128×128
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()
        x_0_corrected = fused_project_128(x_0_flat, y_all)

        # Back to image space
        x_0_corrected = x_0_corrected.reshape(128, 128)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(0).unsqueeze(0)

        # Re-noise
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]
            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    # Final result at 128×128
    x_128 = (x_t.squeeze() + 1) / 2
    x_128 = x_128.clamp(0, 1)

    # Downsample to 64×64
    x_64 = F.avg_pool2d(x_128.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)
    x_64 = x_64.squeeze()

    # Apply contrast correction if enabled
    if contrast_correction and reference is not None:
        x_64 = match_contrast(x_64, reference, method='histogram')

    return x_64


def dps_reconstruction_upsampled(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    guidance_scale: float = 0.5,
    num_steps: int = 100,
    show_progress: bool = True
) -> torch.Tensor:
    """
    DPS reconstruction for 64×64 SPM data using 128×128 PatchCamelyon model.

    Uses gradient guidance at 64×64 level but runs diffusion at 128×128.

    Args:
        y: (m,) measurements (from 64×64 Hadamard patterns)
        H: (m, 4096) measurement matrix (64×64 normalized Hadamard rows)
        diffusion_model: Trained DiffusionModelPCam (128×128)
        guidance_scale: Guidance strength for DPS
        num_steps: Diffusion sampling steps
        show_progress: Show progress bar

    Returns:
        (64, 64) reconstructed image
    """
    device = y.device
    model = diffusion_model
    m = H.shape[0]

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    def downsample_128_to_64(x_128: torch.Tensor) -> torch.Tensor:
        """Downsample 128×128 to 64×64 using average pooling."""
        if x_128.dim() == 2:
            x_128 = x_128.unsqueeze(0).unsqueeze(0)
        elif x_128.dim() == 1:
            x_128 = x_128.reshape(128, 128).unsqueeze(0).unsqueeze(0)
        x_64 = F.avg_pool2d(x_128, kernel_size=2, stride=2)
        return x_64.squeeze()

    # Initialize from noise at 128×128
    x_t = torch.randn(1, 1, 128, 128, device=device)

    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc="DPS (128×128 prior)")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        # Enable gradients for guidance
        x_t = x_t.detach().requires_grad_(True)

        with torch.enable_grad():
            eps = model.model(x_t, t_tensor.float())

            # Estimate x_0
            sqrt_alpha = model.sqrt_alphas_cumprod[t]
            sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
            x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha

            # Convert to [0, 1] image space
            x_0_img = (x_0_pred + 1) / 2

            # Downsample to 64×64 for measurement comparison
            x_0_64 = downsample_128_to_64(x_0_img)
            x_0_flat = x_0_64.flatten()

            # Compute measurement residual
            residual = y - H @ x_0_flat
            residual_norm = torch.sqrt((residual ** 2).sum() + 1e-8)

            # Compute gradient for DPS guidance
            grad = torch.autograd.grad(residual_norm, x_t)[0]

        # CORRECT DPS: Compute DDIM mean FIRST (enforce prior), then apply guidance
        with torch.no_grad():
            x_0_pred_clamped = x_0_pred.clamp(-1, 1)
            eps_detached = eps.detach()

            # Noise-level scaling for guidance (from DPS paper)
            current_guidance = guidance_scale * sqrt_one_minus_alpha.item()

            if t > 0:
                t_prev = max(0, t - step_size)
                sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
                sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

                # DDIM mean using predicted noise (not fresh noise!)
                ddim_mean = sqrt_alpha_prev * x_0_pred_clamped + sqrt_one_minus_alpha_prev * eps_detached

                # Apply guidance to DDIM mean (AFTER prior is enforced)
                x_t = ddim_mean - current_guidance * grad
            else:
                x_t = x_0_pred_clamped - current_guidance * grad

    # Final result
    x_128 = (x_t.squeeze() + 1) / 2
    x_128 = x_128.clamp(0, 1)

    # Downsample to 64×64
    x_64 = F.avg_pool2d(x_128.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2)
    x_64 = x_64.squeeze()

    return x_64


def reconstruct_full_hadamard(data: np.ndarray, intensity_idx: int, n: int = 64):
    """
    Reconstruct using full Hadamard transform (all 4096 patterns).

    Args:
        data: (num_intensities, 8192) raw measurements
        intensity_idx: Which intensity level to reconstruct
        n: Image size (64)

    Returns:
        (n, n) reconstructed image
    """
    H = hadamard(n * n)

    # Extract positive and negative measurements
    pos = data[intensity_idx, 0::2]  # 4096 positive
    neg = data[intensity_idx, 1::2]  # 4096 negative

    # Hadamard coefficients
    coeffs = pos - neg
    coeffs = coeffs - coeffs.mean()  # Remove DC offset

    # Inverse Hadamard transform
    recon = np.abs((coeffs @ H).reshape(n, n))

    # Remove corner artifact
    recon[:3, :3] = recon.mean()

    return recon


def reconstruct_subsampled(data: np.ndarray, intensity_idx: int,
                           sampling_ratio: float, n: int = 64,
                           use_sequency: bool = True):
    """
    Reconstruct using subsampled Hadamard patterns.

    Args:
        data: (num_intensities, 8192) raw measurements
        intensity_idx: Which intensity level
        sampling_ratio: Fraction of patterns to use
        n: Image size
        use_sequency: Use sequency ordering (low-freq first)

    Returns:
        recon: (n, n) reconstructed image
        indices: Pattern indices used
    """
    H_full = hadamard(n * n).astype(np.float32)

    # Compute sequency order
    if use_sequency:
        H_signs = (H_full > 0).astype(float)
        sign_changes = np.abs(np.diff(H_signs, axis=1)).sum(axis=1)
        sequency_order = np.argsort(sign_changes)
    else:
        sequency_order = np.arange(n * n)

    # Select patterns
    num_patterns = int(sampling_ratio * n * n)
    indices = sequency_order[:num_patterns]

    # Extract measurements for selected patterns
    pos = data[intensity_idx, 0::2]
    neg = data[intensity_idx, 1::2]
    coeffs_full = pos - neg

    # Subsampled coefficients and measurement matrix
    coeffs = coeffs_full[indices]
    H = H_full[indices] / np.sqrt(n * n)  # Normalize

    # Backprojection: x = H^T @ y
    recon = H.T @ coeffs
    recon = recon.reshape(n, n)

    # Normalize to [0, 1] range
    recon = (recon - recon.min()) / (recon.max() - recon.min() + 1e-8)

    return recon, indices, H, coeffs


def create_publication_figure(
    data_dir: str,
    output_dir: str,
    intensity_idx: int = 36,
    sampling_ratios: list = [0.1, 0.2, 0.3, 0.5],
    measurement_idx: int = 0,
    model_path: Optional[str] = None,
    device: str = 'cuda',
    dds_steps: int = 100,
    average_measurements: bool = False,
    weighted: bool = False,
):
    """
    Create publication-quality comparison figure.

    Shows reconstruction quality at different sampling ratios.
    Optionally includes DDS reconstruction with diffusion prior.

    Args:
        data_dir: Path to SPM dataset
        output_dir: Output directory for figures
        intensity_idx: Which intensity level to reconstruct
        sampling_ratios: List of sampling ratios to test
        measurement_idx: Which measurement file to use (if not averaging)
        model_path: Path to trained diffusion model (optional)
        device: Torch device
        dds_steps: Number of DDS diffusion steps
        average_measurements: Average across all 10 measurement repetitions
        weighted: Use inverse-variance weighted DDS (uses all repeated measurements)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load diffusion model if provided
    diffusion_model = None
    model_size = None  # Track model size (64 or 128)
    if model_path and Path(model_path).exists():
        print(f"Loading diffusion model from {model_path}...")
        try:
            # Try to detect model type from checkpoint
            checkpoint = torch.load(model_path, map_location=device)
            image_size = checkpoint.get('image_size', 128)

            if image_size == 64:
                from .diffusion import DiffusionModel64
                diffusion_model = DiffusionModel64.from_checkpoint(model_path, device=device)
                model_size = 64
                print("Loaded 64×64 diffusion model.")
            else:
                from .diffusion import DiffusionModelPCam
                diffusion_model = DiffusionModelPCam.from_checkpoint(model_path, device=device)
                model_size = 128
                print("Loaded 128×128 PatchCamelyon model (will use upsampling).")

            diffusion_model.eval()
        except Exception as e:
            print(f"Warning: Could not load diffusion model: {e}")
            import traceback
            traceback.print_exc()
            diffusion_model = None

    # Load data - use averaging for weighted mode
    use_avg = average_measurements or weighted
    if use_avg:
        print("Loading and averaging all measurements...")
    else:
        print(f"Loading measurement {measurement_idx}...")
    data = load_spm_data(data_dir, measurement_idx, average_measurements=use_avg)
    n = 64

    # Full reconstruction (ground truth)
    print("Computing full Hadamard reconstruction...")
    full_recon = reconstruct_full_hadamard(data, intensity_idx)
    full_recon_norm = (full_recon - full_recon.min()) / (full_recon.max() - full_recon.min())

    # Subsampled reconstructions
    print("Computing subsampled reconstructions...")
    reconstructions = {}
    for ratio in sampling_ratios:
        recon, indices, H, y = reconstruct_subsampled(data, intensity_idx, ratio)
        reconstructions[ratio] = {
            'backprojection': recon,
            'indices': indices,
            'H': H,
            'y': y
        }

        # DDS reconstruction if model available
        if diffusion_model is not None:
            if weighted:
                # Weighted reconstruction using repeated measurements
                print(f"  Weighted DDS reconstruction at ratio {ratio}...")
                y_torch, H_torch, weights_torch, _ = get_weighted_measurements(
                    data_dir, intensity_idx, ratio, device=device
                )

                if model_size == 64:
                    dds_recon = dds_reconstruction_weighted(
                        y_torch, H_torch, diffusion_model,
                        weights=weights_torch,
                        num_steps=dds_steps, show_progress=True
                    )
                else:
                    dds_recon = dds_reconstruction_upsampled(
                        y_torch, H_torch, diffusion_model,
                        weights=weights_torch,
                        num_steps=dds_steps, show_progress=True
                    )
            else:
                print(f"  DDS reconstruction at ratio {ratio}...")
                # Convert measurements to torch
                y_torch = torch.from_numpy(y).float().to(device)
                H_torch = torch.from_numpy(H).float().to(device)

                if model_size == 64:
                    # Native 64×64 model
                    dds_recon = dds_reconstruction_64(
                        y_torch, H_torch, diffusion_model,
                        num_steps=dds_steps, show_progress=True
                    )
                else:
                    # 128×128 PCam model with upsampling
                    dds_recon = dds_reconstruction_upsampled(
                        y_torch, H_torch, diffusion_model,
                        num_steps=dds_steps, show_progress=True
                    )
            reconstructions[ratio]['dds'] = dds_recon.cpu().numpy()

    # Determine figure layout
    include_dds = diffusion_model is not None
    n_ratios = len(sampling_ratios)

    if include_dds:
        # 3 rows: Backprojection, DDS, Error comparison
        fig, axes = plt.subplots(3, n_ratios + 1, figsize=(3.5 * (n_ratios + 1), 10.5))
        row_labels = ['Backprojection', 'DDS (Prior)', 'Error (DDS)']
    else:
        # 2 rows: Backprojection, Error
        fig, axes = plt.subplots(2, n_ratios + 1, figsize=(3.5 * (n_ratios + 1), 7))
        row_labels = ['Reconstruction', 'Error Map']

    # First column: Full reconstruction
    axes[0, 0].imshow(full_recon_norm, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Full (100%)', fontweight='bold')
    axes[0, 0].axis('off')

    for row in range(1, len(row_labels)):
        axes[row, 0].text(0.5, 0.5, 'Reference', ha='center', va='center',
                          fontsize=14, transform=axes[row, 0].transAxes)
        axes[row, 0].axis('off')

    # Process each sampling ratio
    for i, ratio in enumerate(sampling_ratios):
        n_patterns = int(ratio * n * n)

        # Row 0: Backprojection
        recon_bp = reconstructions[ratio]['backprojection']
        mse_bp = np.mean((recon_bp - full_recon_norm) ** 2)
        psnr_bp = 10 * np.log10(1.0 / mse_bp) if mse_bp > 0 else np.inf

        axes[0, i + 1].imshow(recon_bp, cmap='gray', vmin=0, vmax=1)
        axes[0, i + 1].set_title(f'ρ={int(ratio*100)}% ({n_patterns})\nPSNR={psnr_bp:.1f}dB',
                                  fontweight='bold', fontsize=10)
        axes[0, i + 1].axis('off')

        if include_dds and 'dds' in reconstructions[ratio]:
            # Row 1: DDS reconstruction
            recon_dds = reconstructions[ratio]['dds']
            mse_dds = np.mean((recon_dds - full_recon_norm) ** 2)
            psnr_dds = 10 * np.log10(1.0 / mse_dds) if mse_dds > 0 else np.inf

            axes[1, i + 1].imshow(recon_dds, cmap='gray', vmin=0, vmax=1)
            axes[1, i + 1].set_title(f'PSNR={psnr_dds:.1f}dB', fontweight='bold', fontsize=10)
            axes[1, i + 1].axis('off')

            # Row 2: DDS error map
            error_dds = np.abs(recon_dds - full_recon_norm)
            im = axes[2, i + 1].imshow(error_dds, cmap='hot', vmin=0, vmax=0.3)
            delta_psnr = psnr_dds - psnr_bp
            axes[2, i + 1].set_title(f'Δ={delta_psnr:+.1f}dB', fontsize=10)
            axes[2, i + 1].axis('off')
        else:
            # Row 1: Error map (backprojection only)
            error = np.abs(recon_bp - full_recon_norm)
            im = axes[1, i + 1].imshow(error, cmap='hot', vmin=0, vmax=0.3)
            axes[1, i + 1].set_title(f'PSNR={psnr_bp:.1f}dB', fontsize=10)
            axes[1, i + 1].axis('off')

    # Add colorbar
    cbar_ax = axes[-1, :]
    cbar = fig.colorbar(im, ax=cbar_ax, orientation='horizontal',
                        fraction=0.05, pad=0.08, shrink=0.6)
    cbar.set_label('Absolute Error', fontsize=12)

    # Row labels
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(label, fontsize=14, fontweight='bold')

    title = f'SPM Reconstruction (Intensity Level {intensity_idx})'
    if weighted:
        title += ' [Weighted]'
    elif average_measurements:
        title += ' [Averaged]'
    if include_dds:
        title += ' - Backprojection vs DDS'
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_weighted" if weighted else ("_avg" if average_measurements else "")
    suffix += "_with_dds" if include_dds else ""
    for ext in ['png', 'pdf']:
        out_file = output_path / f"spm_reconstruction_int{intensity_idx}{suffix}_{timestamp}.{ext}"
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")

    plt.close()

    return reconstructions


def create_sampling_ratio_figure(
    data_dir: str,
    output_dir: str,
    intensity_indices: list = [20, 36, 50],
    sampling_ratios: list = [0.1, 0.2, 0.3, 0.5],
    measurement_idx: int = 0,
):
    """
    Create figure showing multiple intensity levels at different sampling ratios.

    Grid: rows = intensity levels, cols = sampling ratios
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data = load_spm_data(data_dir, measurement_idx)
    n = 64

    n_rows = len(intensity_indices)
    n_cols = len(sampling_ratios) + 1  # +1 for full reconstruction

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))

    for row, int_idx in enumerate(intensity_indices):
        # Full reconstruction
        full_recon = reconstruct_full_hadamard(data, int_idx)
        full_recon_norm = (full_recon - full_recon.min()) / (full_recon.max() - full_recon.min())

        axes[row, 0].imshow(full_recon_norm, cmap='gray', vmin=0, vmax=1)
        if row == 0:
            axes[row, 0].set_title('Full\n(4096 patterns)', fontsize=11, fontweight='bold')
        axes[row, 0].set_ylabel(f'Int. {int_idx}', fontsize=12, fontweight='bold')
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        # Subsampled reconstructions
        for col, ratio in enumerate(sampling_ratios):
            recon, _, _, _ = reconstruct_subsampled(data, int_idx, ratio)

            # Compute PSNR vs full
            mse = np.mean((recon - full_recon_norm) ** 2)
            psnr = 10 * np.log10(1.0 / mse) if mse > 0 else np.inf

            axes[row, col + 1].imshow(recon, cmap='gray', vmin=0, vmax=1)
            if row == 0:
                n_patterns = int(ratio * n * n)
                axes[row, col + 1].set_title(f'ρ={int(ratio*100)}%\n({n_patterns} pat.)',
                                             fontsize=11, fontweight='bold')

            # PSNR overlay
            axes[row, col + 1].text(0.5, 0.02, f'{psnr:.1f} dB',
                                    transform=axes[row, col + 1].transAxes,
                                    fontsize=10, color='white', fontweight='bold',
                                    ha='center', va='bottom',
                                    bbox=dict(boxstyle='round,pad=0.2',
                                             facecolor='black', alpha=0.7))
            axes[row, col + 1].set_xticks([])
            axes[row, col + 1].set_yticks([])

    plt.suptitle('SPM Backprojection Reconstruction (Sequency Ordering)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for ext in ['png', 'pdf']:
        out_file = output_path / f"spm_sampling_ratios_{timestamp}.{ext}"
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Test reconstruction on Zenodo SPM data')

    parser.add_argument('--data_dir', type=str,
                        default='data/zenodo_18412991/dataset',
                        help='Path to SPM dataset')
    parser.add_argument('--output_dir', type=str, default='results/spm_test',
                        help='Output directory')
    parser.add_argument('--intensity_idx', type=int, default=36,
                        help='Intensity level index (0-72)')
    parser.add_argument('--ratio', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.5],
                        help='Sampling ratios to test')
    parser.add_argument('--measurement_idx', type=int, default=0,
                        help='Measurement index (0-9)')
    parser.add_argument('--multi_intensity', action='store_true',
                        help='Create multi-intensity comparison figure')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to trained 64x64 diffusion model for DDS reconstruction')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    parser.add_argument('--dds_steps', type=int, default=100,
                        help='Number of DDS diffusion steps')
    parser.add_argument('--average', action='store_true',
                        help='Average across all 10 measurement repetitions')
    parser.add_argument('--weighted', action='store_true',
                        help='Use inverse-variance weighted DDS (uses all repeated measurements)')

    args = parser.parse_args()

    if args.multi_intensity:
        create_sampling_ratio_figure(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            intensity_indices=[20, 36, 50],
            sampling_ratios=args.ratio,
            measurement_idx=args.measurement_idx
        )
    else:
        create_publication_figure(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            intensity_idx=args.intensity_idx,
            sampling_ratios=args.ratio,
            measurement_idx=args.measurement_idx,
            model_path=args.model_path,
            device=args.device,
            dds_steps=args.dds_steps,
            average_measurements=args.average,
            weighted=args.weighted
        )


if __name__ == '__main__':
    main()
