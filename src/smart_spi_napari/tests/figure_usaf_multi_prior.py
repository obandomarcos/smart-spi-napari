#!/usr/bin/env python3
"""
Publication-ready USAF comparison with multiple diffusion priors (PCam and MNIST).

Uses smoother step scheduling for better diffusion method performance.

Usage:
    python -m oap.pcam.figure_usaf_multi_prior --dps_steps 1000 --dds_steps 1000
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
from typing import Optional, Dict, List, Tuple
import pickle

from .test_zenodo_spm import (
    load_spm_data,
    reconstruct_full_hadamard,
    match_contrast,
)

from .reconstruction_methods import (
    backprojection,
    ridge_regression,
    tv_reconstruction,
)
from .tune_dps_dds_v10 import dps_reconstruction_batched


# Publication-quality figure settings
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})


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


def dds_reconstruction_smooth(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    target_size: int = 64,
    model_size: int = 128,
    num_steps: int = 1000,
    cg_iters: int = 20,
    show_progress: bool = True,
    eta: float = 0.0,  # DDIM eta parameter (0 = deterministic, 1 = DDPM)
) -> torch.Tensor:
    """
    DDS reconstruction with smooth step scheduling.

    Uses DDIM-style sampling with configurable eta for smoother transitions.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained diffusion model
        target_size: Target image size (e.g., 64 for USAF)
        model_size: Model's native size (e.g., 128 for PCam, 32 for MNIST)
        num_steps: Number of sampling steps
        cg_iters: CG iterations for measurement projection
        eta: DDIM stochasticity (0=deterministic, 1=fully stochastic)
    """
    device = y.device
    model = diffusion_model
    m, n = H.shape

    # Ensure steps don't exceed model timesteps
    num_steps = min(num_steps, model.num_timesteps)

    def upsample(x, size):
        """Upsample image to target size."""
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        return F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False).squeeze()

    def downsample(x, size):
        """Downsample image to target size."""
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        return F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False).squeeze()

    def project_to_measurement(x_flat, y_target):
        """Project x to satisfy Hx = y using CG."""
        # Center both
        y_centered = y_target - y_target.mean()

        def matvec(v):
            return H.T @ (H @ v)

        b = H.T @ y_centered
        x = x_flat.clone()
        r = b - matvec(x)
        p = r.clone()
        rsold = (r * r).sum()

        for _ in range(cg_iters):
            Ap = matvec(p)
            alpha = rsold / ((p * Ap).sum() + 1e-10)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if rsnew < 1e-10:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew

        return x

    # Create smooth timestep schedule (linear spacing for smoother transitions)
    # Use all timesteps if num_steps >= num_timesteps, otherwise subsample
    if num_steps >= model.num_timesteps:
        timesteps = list(range(model.num_timesteps - 1, -1, -1))
    else:
        # Linear spacing for smooth transitions
        timesteps = np.linspace(model.num_timesteps - 1, 0, num_steps, dtype=int).tolist()
        # Ensure 0 is included
        if timesteps[-1] != 0:
            timesteps.append(0)

    # Initialize from noise at model resolution
    x_t = torch.randn(1, 1, model_size, model_size, device=device)

    iterator = tqdm(timesteps, desc="DDS (smooth)") if show_progress else timesteps

    for i, t in enumerate(iterator):
        t_tensor = torch.tensor([t], device=device)

        with torch.no_grad():
            # Predict noise
            eps = model.model(x_t, t_tensor.float())

            # Estimate x_0 from noise prediction
            alpha_t = model.alphas_cumprod[t]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)

            x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
            x_0_pred = x_0_pred.clamp(-1, 1)

            # Apply measurement constraint at target resolution
            x_0_target = downsample((x_0_pred.squeeze() + 1) / 2, target_size)
            x_0_flat = x_0_target.flatten()
            x_0_proj = project_to_measurement(x_0_flat, y)
            x_0_proj = x_0_proj.clamp(0, 1)

            # Upsample back to model resolution
            x_0_model = upsample(x_0_proj.view(target_size, target_size), model_size)
            x_0_model = x_0_model * 2 - 1  # Back to [-1, 1]
            x_0_model = x_0_model.unsqueeze(0).unsqueeze(0)

            # DDIM-style step
            if t > 0:
                t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0
                alpha_prev = model.alphas_cumprod[t_prev]
                sqrt_alpha_prev = torch.sqrt(alpha_prev)

                # Compute sigma for DDIM
                sigma_t = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_prev)

                # Predicted direction
                pred_dir = torch.sqrt(1 - alpha_prev - sigma_t**2) * eps

                # Next state
                x_t = sqrt_alpha_prev * x_0_model + pred_dir

                if eta > 0:
                    x_t = x_t + sigma_t * torch.randn_like(x_t)
            else:
                x_t = x_0_model

    # Final result at target resolution
    x_final = downsample((x_t.squeeze() + 1) / 2, target_size)
    return x_final.clamp(0, 1)


def dps_reconstruction_multires(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    target_size: int = 64,
    model_size: int = 128,
    guidance_scale: float = 1.0,
    num_steps: int = 200,
    n_samples: int = 1,
    show_progress: bool = True,
    cg_iters: int = 50,
    eta: float = 0.0,
) -> torch.Tensor:
    """
    DPS reconstruction with proper multi-resolution Tweedie estimate.

    Implements:
        x̂₀(x_t) = U( (D(x_t) - √(1-ᾱ_t) ε_θ(D(x_t), t)) / √ᾱ_t )

    Where:
        D() = downsample to model resolution
        U() = upsample to target resolution
        ε_θ operates at model resolution
        Measurement gradient computed at target resolution

    Args:
        y: (m,) measurements at target_size resolution
        H: (m, n) measurement matrix at target_size resolution
        diffusion_model: Trained diffusion model at model_size resolution
        target_size: Target image size (e.g., 64 for USAF)
        model_size: Model's native size (e.g., 128 for PCam, 32 for MNIST)
        guidance_scale: DPS guidance strength
        num_steps: Number of diffusion steps
        n_samples: Number of posterior samples
        show_progress: Show progress bar
        cg_iters: CG iterations for projection
        eta: DDIM stochasticity (0=deterministic)
    """
    device = y.device
    model = diffusion_model
    n_target = target_size * target_size

    # Ensure float32
    y = y.float()
    H = H.float()

    # Clamp num_steps
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    def upsample(x, size):
        """Upsample image to target size."""
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        return F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)

    def downsample(x, size):
        """Downsample image to target size."""
        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        return F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)

    # Create timestep schedule
    if num_steps >= model.num_timesteps:
        timesteps = list(range(model.num_timesteps - 1, -1, -1))
    else:
        timesteps = np.linspace(model.num_timesteps - 1, 0, num_steps, dtype=int).tolist()
        if timesteps[-1] != 0:
            timesteps.append(0)

    # Initialize x_t at TARGET resolution (where measurements live)
    x_t = torch.randn(n_samples, 1, target_size, target_size, device=device)

    iterator = tqdm(timesteps, desc="DPS (multires)") if show_progress else timesteps

    for i, t in enumerate(iterator):
        t_tensor = torch.tensor([t], device=device).float()
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Linear decay guidance
        progress = i / max(len(timesteps) - 1, 1)
        current_guidance = guidance_scale * (1.0 - 0.8 * progress)

        # Enable gradients for x_t at TARGET resolution
        x_t = x_t.detach().requires_grad_(True)

        # === Multi-resolution Tweedie: x̂₀ = U((D(x_t) - √(1-ᾱ)ε_θ(D(x_t))) / √ᾱ) ===

        # D(x_t): Downsample to model resolution
        x_t_model = downsample(x_t, model_size)  # (n_samples, 1, model_size, model_size)

        # ε_θ(D(x_t), t): Run denoiser at model resolution
        t_batch = t_tensor.expand(n_samples)
        eps = model.model(x_t_model, t_batch)

        # Tweedie at model resolution
        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_model = (x_t_model - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # U(...): Upsample Tweedie to target resolution
        x_0_target = upsample(x_0_model, target_size)  # (n_samples, 1, target_size, target_size)

        # Convert to [0, 1] for measurement
        x_0_01 = (x_0_target.squeeze(1) + 1) / 2  # (n_samples, target_size, target_size)

        # Compute measurement loss at TARGET resolution
        total_loss = 0
        for s in range(n_samples):
            x_0_flat = x_0_01[s].flatten()
            residual = y - H @ x_0_flat
            total_loss = total_loss + 0.5 * (residual ** 2).sum()

        # Gradient w.r.t. x_t at target resolution
        grad = torch.autograd.grad(total_loss, x_t)[0]

        # Detach for sampling
        x_t = x_t.detach()

        # Gradient clipping
        grad_norm = grad.norm()
        if grad_norm > 1.0:
            grad = grad / grad_norm

        # NaN check
        if torch.isnan(grad).any():
            grad = torch.zeros_like(grad)

        # DDIM step at target resolution
        # Need to recompute x_0_target without gradients
        with torch.no_grad():
            x_t_model_ng = downsample(x_t, model_size)
            eps_ng = model.model(x_t_model_ng, t_batch)
            x_0_model_ng = (x_t_model_ng - sqrt_one_minus_alpha_t * eps_ng) / sqrt_alpha_t
            x_0_model_ng = x_0_model_ng.clamp(-1, 1)
            x_0_target_ng = upsample(x_0_model_ng, target_size)

            if t_prev > 0:
                alpha_prev = model.alphas_cumprod[t_prev]
                alpha_t = model.alphas_cumprod[t]
                sqrt_alpha_prev = torch.sqrt(alpha_prev)

                # DDIM sigma
                sigma_t = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_prev)

                # Upsample eps to target resolution for direction
                eps_target = upsample(eps_ng, target_size)
                pred_dir = torch.sqrt(1 - alpha_prev - sigma_t**2) * eps_target

                # DDIM mean
                x_t = sqrt_alpha_prev * x_0_target_ng + pred_dir

                # Apply guidance AFTER DDIM mean
                x_t = x_t - current_guidance * grad

                if eta > 0:
                    x_t = x_t + sigma_t * torch.randn_like(x_t)
            else:
                x_t = x_0_target_ng - current_guidance * grad

        # NaN check
        if torch.isnan(x_t).any():
            x_t = x_0_target_ng

    # Final result
    x_out = (x_t.squeeze(1) + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Return mean if multiple samples
    if n_samples > 1:
        x_out = x_out.mean(dim=0)
    else:
        x_out = x_out.squeeze(0)

    return x_out


def compute_psnr(recon: np.ndarray, gt: np.ndarray) -> float:
    """Compute PSNR between reconstruction and ground truth."""
    mse = np.mean((recon - gt) ** 2)
    if mse < 1e-10:
        return 50.0
    return 10 * np.log10(1.0 / mse)


def compute_ssim(recon: np.ndarray, gt: np.ndarray) -> float:
    """Compute SSIM between reconstruction and ground truth."""
    try:
        from skimage.metrics import structural_similarity as ssim
        return ssim(recon, gt, data_range=1.0)
    except:
        return 0.0


def run_usaf_comparison(
    data_dir: str = 'data/zenodo_18412991/dataset',
    output_dir: str = 'results/usaf_comparison',
    intensity_idx: int = 36,
    sampling_ratios: List[float] = [0.05, 0.1, 0.2, 0.3],
    device: str = 'cuda',
    pcam_model_path: str = 'models/pcam/20260803_211246/best_model.pt',
    dps_steps: int = 200,
    dds_steps: int = 200,
    dps_guidance: float = 1.0,
    n_samples: int = 10,
    eta: float = 0.0,  # DDIM eta (0 = deterministic)
    save_data: bool = True,
):
    """
    Run USAF reconstruction comparison with multiple priors.

    Compares:
    - Backprojection, Ridge, TV (classical)
    - DPS/DDS with PCam prior (128x128 model)
    - DPS/DDS with MNIST prior (32x32 model)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    data_path = output_path / 'data'
    data_path.mkdir(exist_ok=True)

    n = 64  # USAF resolution

    # Load diffusion models
    pcam_model = None
    mnist_model = None

    # PCam model (128x128)
    if Path(pcam_model_path).exists():
        print(f"Loading PCam diffusion model from {pcam_model_path}...")
        try:
            from .diffusion import DiffusionModelPCam
            pcam_model = DiffusionModelPCam.from_checkpoint(pcam_model_path, device=device)
            pcam_model.eval()
            print(f"  Loaded PCam model (128x128, {pcam_model.num_timesteps} timesteps)")
        except Exception as e:
            print(f"  Failed: {e}")

    # MNIST model (32x32) - use DiffusionReconstructor which auto-loads/trains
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
        # Extract the underlying diffusion model
        mnist_model = mnist_reconstructor.diffusion
        print(f"  Loaded MNIST model (32x32, {mnist_model.num_timesteps} timesteps)")
    except Exception as e:
        print(f"  Failed to load MNIST model: {e}")
        import traceback
        traceback.print_exc()
        mnist_model = None

    # Load DRUNet denoiser for DPIR
    drunet_denoiser = None
    drunet_path = Path("data/zenodo_18412991/pretrained/drunet_gray.pth")
    if drunet_path.exists():
        print(f"Loading DRUNet denoiser from {drunet_path}...")
        try:
            import sys
            sys.path.insert(0, str(drunet_path.parent.parent))
            from drunet_denoiser import DRUNetDenoiser
            drunet_denoiser = DRUNetDenoiser(device=device, grayscale=True)
            print("  Loaded DRUNet denoiser")
        except Exception as e:
            print(f"  Failed to load DRUNet: {e}")

    # Compute Hadamard matrix with 2D sequency ordering for square subsetting
    print("Computing Hadamard matrix...")
    N = n * n
    H_full = hadamard(N).astype(np.float32)

    # Reshape to get 2D patterns
    patterns = (H_full > 0).reshape(N, n, n)

    # Compute horizontal and vertical sequencies
    sx = np.count_nonzero(patterns[:, 0, 1:] != patterns[:, 0, :-1], axis=1)
    sy = np.count_nonzero(patterns[:, 1:, 0] != patterns[:, :-1, 0], axis=1)

    # Build 2D sequency lookup table: sequency_order[sy, sx] = row index in H_full
    sequency_order = np.empty((n, n), dtype=np.int64)
    sequency_order[sy, sx] = np.arange(N)

    # Load reference
    print(f"Loading USAF data (intensity level {intensity_idx})...")
    data = load_spm_data(data_dir, 0, average_measurements=True)
    reference = reconstruct_full_hadamard(data, intensity_idx)
    reference = (reference - reference.min()) / (reference.max() - reference.min() + 1e-8)
    ref_torch = torch.from_numpy(reference.astype(np.float32)).to(device)

    # Results storage
    results = {
        'config': {
            'intensity_idx': intensity_idx,
            'sampling_ratios': sampling_ratios,
            'dps_steps': dps_steps,
            'dds_steps': dds_steps,
            'dps_guidance': dps_guidance,
            'n_samples': n_samples,
            'eta': eta,
        },
        'reference': reference,
        'reconstructions': {},  # {ratio: {method: image}}
        'metrics': {},  # {ratio: {method: {psnr, ssim}}}
    }

    # Define methods
    methods = ['Backprojection', 'Ridge', 'TV']
    if drunet_denoiser:
        methods.append('DPIR')
    if pcam_model:
        methods.extend(['DPS (PCam)', 'DDS (PCam)'])
    if mnist_model:
        methods.extend(['DPS (MNIST)', 'DDS (MNIST)'])

    print(f"\n{'='*70}")
    print(f"USAF Multi-Prior Comparison")
    print(f"Methods: {methods}")
    print(f"Sampling ratios: {[f'{r*100:.0f}%' for r in sampling_ratios]}")
    print(f"DPS steps: {dps_steps}, DDS steps: {dds_steps}, eta: {eta}")
    print(f"{'='*70}\n")

    # Run comparison for each sampling ratio
    for ratio in sampling_ratios:
        print(f"\n{'='*50}")
        print(f"Sampling ratio: {ratio*100:.0f}% ({int(ratio * n * n)} patterns)")
        print(f"{'='*50}")

        results['reconstructions'][ratio] = {}
        results['metrics'][ratio] = {}

        # Setup measurement matrix with square subsetting
        num_patterns = int(ratio * n * n)
        # Select a square k×k in the 2D sequency plane
        k = int(np.sqrt(num_patterns))
        indices_2d = sequency_order[:k, :k]
        indices = indices_2d.ravel()
        # Update num_patterns to actual selected count
        num_patterns = len(indices)
        H = (H_full[indices] / np.sqrt(n * n)).astype(np.float32)
        H_torch = torch.from_numpy(H).to(device)

        # Get measurements
        pos = data[intensity_idx, 0::2]
        neg = data[intensity_idx, 1::2]
        coeffs = pos - neg
        coeffs = coeffs - coeffs.mean()
        y = coeffs[indices]
        y_torch = torch.from_numpy(y.astype(np.float32)).to(device)

        # 0. Backprojection
        print("  Backprojection...")
        recon = backprojection(y_torch, H_torch, image_size=n)
        recon_np = recon.cpu().numpy()
        recon_np = optimal_scale_normalize(recon_np, reference)
        psnr = compute_psnr(recon_np, reference)
        ssim = compute_ssim(recon_np, reference)
        results['reconstructions'][ratio]['Backprojection'] = recon_np
        results['metrics'][ratio]['Backprojection'] = {'psnr': psnr, 'ssim': ssim}
        print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

        # 1. Ridge Regression
        print("  Ridge Regression...")
        recon = ridge_regression(y_torch, H_torch, image_size=n)
        recon_np = recon.cpu().numpy()
        recon_np = optimal_scale_normalize(recon_np, reference)
        psnr = compute_psnr(recon_np, reference)
        ssim = compute_ssim(recon_np, reference)
        results['reconstructions'][ratio]['Ridge'] = recon_np
        results['metrics'][ratio]['Ridge'] = {'psnr': psnr, 'ssim': ssim}
        print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

        # 2. Total Variation
        print("  Total Variation...")
        recon = tv_reconstruction(y_torch, H_torch, image_size=n, lambda_tv=0.0001,
                                 num_iters=300, show_progress=False)
        recon_np = recon.cpu().numpy()
        recon_np = optimal_scale_normalize(recon_np, reference)
        psnr = compute_psnr(recon_np, reference)
        ssim = compute_ssim(recon_np, reference)
        results['reconstructions'][ratio]['TV'] = recon_np
        results['metrics'][ratio]['TV'] = {'psnr': psnr, 'ssim': ssim}
        print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

        # 3. DPIR (if DRUNet available)
        if drunet_denoiser:
            print("  DPIR...")
            try:
                from .reconstruction_methods import dpir_reconstruction
                recon = dpir_reconstruction(
                    y_torch, H_torch, drunet_denoiser.denoise, image_size=n,
                    num_iters=50, lambda_reg=0.5, show_progress=False
                )
                recon_np = recon.cpu().numpy()
                recon_np = optimal_scale_normalize(recon_np, reference)
                psnr = compute_psnr(recon_np, reference)
                ssim = compute_ssim(recon_np, reference)
                results['reconstructions'][ratio]['DPIR'] = recon_np
                results['metrics'][ratio]['DPIR'] = {'psnr': psnr, 'ssim': ssim}
                print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")
            except Exception as e:
                print(f"    DPIR failed: {e}")

        # 4-5. DPS/DDS with PCam
        if pcam_model:
            print(f"  DPS (PCam, {dps_steps} steps)...")
            recon = dps_reconstruction_multires(
                y_torch, H_torch, pcam_model,
                target_size=64, model_size=128,
                guidance_scale=dps_guidance,
                num_steps=dps_steps,
                n_samples=n_samples,
                show_progress=True
            )
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DPS (PCam)'] = recon_np
            results['metrics'][ratio]['DPS (PCam)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

            print(f"  DDS (PCam, {dds_steps} steps)...")
            recon = dds_reconstruction_smooth(
                y_torch, H_torch, pcam_model,
                target_size=64, model_size=128,
                num_steps=dds_steps,
                eta=eta,
                show_progress=True
            )
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DDS (PCam)'] = recon_np
            results['metrics'][ratio]['DDS (PCam)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

        # 5-6. DPS/DDS with MNIST
        if mnist_model:
            print(f"  DPS (MNIST, {dps_steps} steps)...")
            recon = dps_reconstruction_multires(
                y_torch, H_torch, mnist_model,
                target_size=64, model_size=32,
                guidance_scale=dps_guidance,
                num_steps=min(dps_steps, mnist_model.num_timesteps),
                n_samples=n_samples,
                show_progress=True
            )
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DPS (MNIST)'] = recon_np
            results['metrics'][ratio]['DPS (MNIST)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

            print(f"  DDS (MNIST, {dds_steps} steps)...")
            recon = dds_reconstruction_smooth(
                y_torch, H_torch, mnist_model,
                target_size=64, model_size=32,
                num_steps=min(dds_steps, mnist_model.num_timesteps),
                eta=eta,
                show_progress=True
            )
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DDS (MNIST)'] = recon_np
            results['metrics'][ratio]['DDS (MNIST)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

    # Save intermediate data
    if save_data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pickle_path = data_path / f"usaf_multi_prior_{timestamp}.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"\nSaved data to {pickle_path}")
        results['_data_path'] = str(pickle_path)
        results['_timestamp'] = timestamp

    # Create figure
    create_comparison_figure(results, output_path, methods)

    return results


def create_comparison_figure(results: dict, output_path: Path, methods: List[str]):
    """Create publication-ready comparison figure."""
    reference = results['reference']
    reconstructions = results['reconstructions']
    metrics = results['metrics']
    sampling_ratios = results['config']['sampling_ratios']

    n_rows = len(sampling_ratios)
    n_cols = 1 + len(methods)  # GT + methods

    fig_width = 1.2 * n_cols
    fig_height = 1.2 * n_rows + 0.5

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))

    if n_rows == 1:
        axes = axes.reshape(1, -1)

    plt.subplots_adjust(wspace=0.02, hspace=0.15, left=0.06, right=0.98, top=0.98, bottom=0.02)

    for row, ratio in enumerate(sampling_ratios):
        # Ground truth
        ax = axes[row, 0]
        ax.imshow(reference, cmap='gray', vmin=0, vmax=1)
        if row == 0:
            ax.set_title('Ground Truth', fontsize=9, fontweight='bold')
        ax.set_ylabel(f'{ratio*100:.0f}%', fontsize=9, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])

        # Methods
        for col, method in enumerate(methods):
            ax = axes[row, col + 1]

            recon = reconstructions[ratio].get(method)
            met = metrics[ratio].get(method, {})

            if recon is not None:
                ax.imshow(recon, cmap='gray', vmin=0, vmax=1)
                psnr = met.get('psnr', 0)
                ssim = met.get('ssim', 0)
                ax.text(0.5, 0.02, f'{psnr:.1f} dB / {ssim:.2f}',
                       transform=ax.transAxes, ha='center', va='bottom',
                       fontsize=6, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.1', facecolor='black', alpha=0.7))
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)

            if row == 0:
                ax.set_title(method, fontsize=8, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])

    # Save
    timestamp = results.get('_timestamp', datetime.now().strftime("%Y%m%d_%H%M%S"))
    for ext in ['png', 'pdf']:
        out_file = output_path / f"usaf_multi_prior_{timestamp}.{ext}"
        fig.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='USAF multi-prior comparison')

    parser.add_argument('--data_dir', type=str, default='data/zenodo_18412991/dataset')
    parser.add_argument('--output_dir', type=str, default='results/usaf_comparison')
    parser.add_argument('--intensity_idx', type=int, default=36)
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.05, 0.1, 0.2, 0.3])
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--pcam_model', type=str, default='models/pcam/20260803_211246/best_model.pt')
    parser.add_argument('--dps_steps', type=int, default=200)
    parser.add_argument('--dds_steps', type=int, default=200)
    parser.add_argument('--dps_guidance', type=float, default=1.0)
    parser.add_argument('--n_samples', type=int, default=10,
                       help='Number of posterior samples for DPS')
    parser.add_argument('--eta', type=float, default=0.0,
                       help='DDIM eta (0=deterministic, 1=fully stochastic)')

    args = parser.parse_args()

    run_usaf_comparison(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        intensity_idx=args.intensity_idx,
        sampling_ratios=args.ratios,
        device=args.device,
        pcam_model_path=args.pcam_model,
        dps_steps=args.dps_steps,
        dds_steps=args.dds_steps,
        dps_guidance=args.dps_guidance,
        n_samples=args.n_samples,
        eta=args.eta,
    )


if __name__ == '__main__':
    main()
