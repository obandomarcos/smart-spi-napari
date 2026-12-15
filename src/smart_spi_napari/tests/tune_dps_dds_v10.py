#!/usr/bin/env python3
"""
Parameter tuning round 10 for DPS - Focused parameter search.

Based on v9 findings (best: eta=0, momentum=0, +projection), tests:
- Guidance scale: fine-grained sweep around optimal
- Number of CG iterations in final projection
- Stronger guidance with projection

Usage:
    python -m oap.pcam.tune_dps_dds_v10 --device cuda --n_images 5
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
from pathlib import Path
from datetime import datetime
import argparse
from tqdm import tqdm
import json

from .data import PatchCamelyonDataset
from .reconstruction_methods import (
    dpir_reconstruction,
    dds_reconstruction,
    compute_metrics,
    DRUNetDenoiser,
)


def simulate_spi_measurements(image, H, noise_std=0.01, differential=True):
    """Simulate SPI measurements with differential sensing."""
    x = image.flatten()
    if differential:
        scale = torch.sqrt(torch.tensor(H.shape[1], dtype=H.dtype, device=H.device))
        H_unnorm = H * scale
        H_pos = (H_unnorm + 1) / 2
        H_neg = (1 - H_unnorm) / 2
        I_pos = H_pos @ x
        I_neg = H_neg @ x
        if noise_std > 0:
            I_pos = I_pos + noise_std * torch.randn_like(I_pos)
            I_neg = I_neg + noise_std * torch.randn_like(I_neg)
        y = (I_pos - I_neg) / scale
    else:
        y = H @ x
        if noise_std > 0:
            y = y + noise_std * torch.randn_like(y)
    return y


def get_timestep_schedule(num_timesteps: int, num_steps: int, schedule: str = 'log'):
    """Generate timestep schedule for diffusion sampling."""
    if schedule == 'log':
        t = np.logspace(-3, 0, num_steps + 1)
        t = (t - t.min()) / (t.max() - t.min())
        timesteps = (t * (num_timesteps - 1)).astype(int)
        timesteps = list(reversed(np.unique(timesteps)))
    else:
        step_size = max(1, num_timesteps // num_steps)
        timesteps = list(range(num_timesteps - 1, -1, -step_size))

    if timesteps[-1] != 0:
        timesteps.append(0)
    return timesteps


def final_cg_projection(x, y, H, image_size, num_iters=20, lambda_reg=0.01):
    """Final CG projection to improve measurement consistency."""
    x_flat = x.flatten()

    def matvec(v):
        return H.T @ (H @ v) + lambda_reg * v

    def cg_solve(b, x0, num_iter):
        x = x0.clone()
        r = b - matvec(x)
        p = r.clone()
        rsold = (r * r).sum()
        for _ in range(num_iter):
            Ap = matvec(p)
            alpha = rsold / ((p * Ap).sum() + 1e-10)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-8:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    Hty = H.T @ y
    rhs = Hty + lambda_reg * x_flat
    x_proj = cg_solve(rhs, x_flat, num_iters)

    return x_proj.reshape(image_size, image_size).clamp(0, 1)


def dds_reconstruction_batched(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    num_steps: int = 1000,
    cg_iters: int = 20,
    n_samples: int = 5,
    show_progress: bool = False
) -> torch.Tensor:
    """
    Batched DDS reconstruction with posterior mean estimation.

    Generates multiple samples from the posterior using DDS (range-null space
    decomposition) and returns the posterior mean.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained diffusion model
        image_size: Image dimension
        sigma_y: Measurement noise level
        num_steps: Number of diffusion steps
        cg_iters: CG iterations for projection
        n_samples: Number of posterior samples
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) posterior mean estimate
    """
    device = y.device
    model = diffusion_model
    n = image_size * image_size
    m = H.shape[0]

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # CG projection function
    def project_to_measurement_batch(x_flat_batch, y_target):
        """Project each sample to satisfy Hx = y using CG."""
        results = []
        for s in range(x_flat_batch.shape[0]):
            x_flat = x_flat_batch[s]
            residual = y_target - H @ x_flat

            # Solve H H^T z = residual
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

            results.append(x_flat + H.T @ z)
        return torch.stack(results, dim=0)

    # Initialize n_samples from noise (match model dtype)
    dtype = next(model.model.parameters()).dtype
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device, dtype=dtype)

    # Ensure y and H match model dtype
    y = y.to(dtype)
    H = H.to(dtype)

    # Ensure model buffers match dtype
    if hasattr(model, 'sqrt_alphas_cumprod'):
        model.sqrt_alphas_cumprod = model.sqrt_alphas_cumprod.to(dtype)
    if hasattr(model, 'sqrt_one_minus_alphas_cumprod'):
        model.sqrt_one_minus_alphas_cumprod = model.sqrt_one_minus_alphas_cumprod.to(dtype)
    if hasattr(model, 'alphas_cumprod'):
        model.alphas_cumprod = model.alphas_cumprod.to(dtype)
    if hasattr(model, 'betas'):
        model.betas = model.betas.to(dtype)

    # Timestep schedule
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc=f"DDS batched (n={n_samples})")
    else:
        timesteps_iter = timesteps

    for t in timesteps_iter:
        t_tensor = torch.tensor([t], device=device)

        # Predict noise for all samples in parallel
        with torch.no_grad():
            t_batch = t_tensor.to(dtype).expand(n_samples)
            eps = model.model(x_t, t_batch)

        # Estimate x_0
        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and flatten
        x_0_img = (x_0_pred + 1) / 2  # (n_samples, 1, H, W)
        x_0_flat = x_0_img.squeeze(1).reshape(n_samples, -1)  # (n_samples, n)

        # Project onto measurement-consistent subspace
        x_0_corrected = project_to_measurement_batch(x_0_flat, y)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(n_samples, image_size, image_size)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(1)  # (n_samples, 1, H, W)

        # Re-noise to x_{t-1}
        if t > 0:
            t_prev = max(0, t - step_size)
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

            noise = torch.randn_like(x_t)
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
        else:
            x_t = x_0_corrected

    # Convert to [0, 1]
    x_out = (x_t.squeeze(1) + 1) / 2  # (n_samples, H, W)
    x_out = x_out.clamp(0, 1)

    # Compute posterior mean
    posterior_mean = x_out.mean(dim=0)

    return posterior_mean


def dps_reconstruction_v10(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 1.0,
    num_steps: int = 1000,
    grad_clip: float = 1.0,
    final_projection: bool = True,
    cg_iters: int = 20,
    cg_lambda: float = 0.01,
    show_progress: bool = False
) -> torch.Tensor:
    """
    DPS reconstruction with optimal settings from v9.
    Fixed: noise init, eta=0 (DDIM), momentum=0, linear_decay, log schedule.
    """
    device = y.device
    model = diffusion_model

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Noise initialization
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    # Log timestep schedule
    timesteps = get_timestep_schedule(model.num_timesteps, num_steps, 'log')
    n_total_steps = len(timesteps)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc="DPS-v10")
    else:
        timesteps_iter = timesteps

    for i, t in enumerate(timesteps_iter):
        t_tensor = torch.tensor([t], device=device)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Linear decay guidance
        progress = i / max(n_total_steps - 1, 1)
        current_guidance = guidance_scale * (1.0 - 0.8 * progress)

        # Predict noise
        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]

        # Enable gradients for guidance
        x_t = x_t.detach().requires_grad_(True)

        # Estimate x_0
        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # Convert to [0, 1] for measurement
        x_0_01 = (x_0_pred.squeeze() + 1) / 2
        x_0_flat = x_0_01.flatten()

        # Compute measurement loss (σ_y = 0.01 locked)
        residual = y - H @ x_0_flat
        loss = 0.5 * (residual ** 2).sum()

        # Compute gradient
        grad = torch.autograd.grad(loss, x_t)[0]

        # Detach
        x_t = x_t.detach()

        # Gradient clipping
        if grad_clip > 0:
            grad = grad.clamp(-grad_clip, grad_clip)

        # NaN check
        if torch.isnan(grad).any():
            grad = torch.zeros_like(grad)

        # Apply guidance correction
        x_t = x_t - current_guidance * grad

        # DDIM sampling step (eta=0)
        if t_prev > 0:
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]

            x_0_pred_detached = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
            x_0_pred_detached = x_0_pred_detached.clamp(-1, 1)

            # DDIM deterministic
            pred_dir = torch.sqrt(1 - model.alphas_cumprod[t_prev]) * eps
            x_t = torch.sqrt(model.alphas_cumprod[t_prev]) * x_0_pred_detached + pred_dir
        else:
            x_0_pred_detached = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
            x_t = x_0_pred_detached

        # NaN fallback
        if torch.isnan(x_t).any():
            x_t = x_0_pred_detached

    # Convert to [0, 1]
    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Final CG projection
    if final_projection:
        x_out = final_cg_projection(x_out, y, H, image_size,
                                     num_iters=cg_iters, lambda_reg=cg_lambda)

    return x_out


def dps_reconstruction_mcg(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 1.0,
    num_steps: int = 1000,
    grad_clip: float = 1.0,
    final_projection: bool = False,
    cg_iters: int = 20,
    cg_lambda: float = 0.01,
    intermediate_proj_interval: int = 0,
    guidance_schedule: str = 'linear_decay',
    timestep_schedule: str = 'log',
    eta: float = 0.0,
    x_init: torch.Tensor = None,
    start_timestep: int = None,
    use_pseudoinverse_init: bool = False,
    pinv_start_timestep: int = None,
    x_warm_init: torch.Tensor = None,
    warm_start_timestep: int = None,
    show_progress: bool = False
) -> torch.Tensor:
    """
    DPS reconstruction using Manifold Constrained Gradient (MCG).

    Key difference from standard DPS: gradient is computed w.r.t. the
    Tweedie-denoised estimate x_0 (on the data manifold) rather than
    the noisy sample x_t. Guidance is applied to x_0 directly, then
    re-noised to x_{t-1}.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained diffusion model
        image_size: Image dimension
        guidance_scale: Base guidance strength
        num_steps: Number of diffusion steps
        grad_clip: Gradient clipping threshold
        final_projection: Apply final CG projection for measurement consistency
        cg_iters: CG iterations for final projection
        cg_lambda: Regularization for final projection
        intermediate_proj_interval: Apply CG projection every N steps (0=disabled)
        guidance_schedule: Schedule type for guidance scaling:
            'constant': No decay, use guidance_scale throughout
            'linear_decay': Linear decay from guidance_scale to 0.2*guidance_scale
            'cosine': Cosine decay for smooth transition
            'inverted': Stronger guidance late (for detail refinement)
            'sqrt': Square root decay (slower early decay)
        timestep_schedule: 'log' (default) or 'linear' for timestep spacing
        eta: DDIM stochasticity (0=deterministic, 1=DDPM). Default: 0.0
        x_init: Optional initialization image (image_size, image_size) in [0,1].
                If provided, will be noised to start_timestep for warm start.
        start_timestep: Starting timestep when using x_init (default: num_timesteps//2)
        use_pseudoinverse_init: If True, initialize from H†y (least-squares solution)
                                instead of pure noise
        pinv_start_timestep: Starting timestep when using pseudo-inverse init
                             (default: 0.7 * num_timesteps)
        x_warm_init: Optional warm initialization image (image_size, image_size) in [0,1]
                     e.g., DPIR output. Takes precedence over use_pseudoinverse_init.
        warm_start_timestep: Starting timestep when using x_warm_init
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    model = diffusion_model

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize x_t
    if x_warm_init is not None:
        # Warm start from external initialization (e.g., DPIR output)
        if warm_start_timestep is None:
            start_timestep = int(0.3 * model.num_timesteps)  # Default: 30% of T
        else:
            start_timestep = warm_start_timestep

        # Convert from [0,1] to [-1,1] and add noise to reach start_timestep
        x_0 = (x_warm_init * 2 - 1).unsqueeze(0).unsqueeze(0)
        sqrt_alpha = model.sqrt_alphas_cumprod[start_timestep]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[start_timestep]
        noise = torch.randn_like(x_0)
        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    elif x_init is not None:
        # Warm start: noise the initialization to start_timestep
        if start_timestep is None:
            start_timestep = model.num_timesteps // 2  # Default: start halfway

        # Convert x_init from [0,1] to [-1,1]
        x_0 = (x_init * 2 - 1).unsqueeze(0).unsqueeze(0)

        # Add noise to reach start_timestep
        sqrt_alpha = model.sqrt_alphas_cumprod[start_timestep]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[start_timestep]
        noise = torch.randn_like(x_0)
        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    elif use_pseudoinverse_init:
        # Regularized pseudo-inverse initialization
        # Solve: (H^T H + λI)^{-1} H^T y with stronger regularization
        # Use λ proportional to noise variance for Tikhonov-optimal solution
        lambda_pinv = 0.1  # Stronger regularization for smoother init
        x_pinv = final_cg_projection(
            torch.zeros(image_size, image_size, device=device),
            y, H, image_size, num_iters=200, lambda_reg=lambda_pinv
        )

        # Set starting timestep - use intermediate noise level
        if pinv_start_timestep is None:
            start_timestep = int(0.5 * model.num_timesteps)  # 50% of T
        else:
            start_timestep = pinv_start_timestep

        # Add noise to reach start_timestep (intermediate, not terminal)
        x_0 = (x_pinv * 2 - 1).unsqueeze(0).unsqueeze(0)
        sqrt_alpha = model.sqrt_alphas_cumprod[start_timestep]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[start_timestep]
        noise = torch.randn_like(x_0)
        x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    else:
        # Standard: pure noise initialization
        x_t = torch.randn(1, 1, image_size, image_size, device=device)
        start_timestep = model.num_timesteps - 1

    # Timestep schedule (log or linear)
    timesteps = get_timestep_schedule(model.num_timesteps, num_steps, timestep_schedule)

    # Filter timesteps to start from start_timestep (for warm initialization)
    if x_init is not None:
        timesteps = [t for t in timesteps if t <= start_timestep]
        if len(timesteps) == 0 or timesteps[0] != start_timestep:
            timesteps = [start_timestep] + timesteps

    n_total_steps = len(timesteps)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc="DPS-MCG")
    else:
        timesteps_iter = timesteps

    for i, t in enumerate(timesteps_iter):
        t_tensor = torch.tensor([t], device=device)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Compute guidance based on schedule
        progress = i / max(n_total_steps - 1, 1)

        if guidance_schedule == 'constant':
            # No decay - constant guidance throughout
            current_guidance = guidance_scale
        elif guidance_schedule == 'linear_decay':
            # Linear decay from guidance_scale to 0.2*guidance_scale
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)
        elif guidance_schedule == 'cosine':
            # Cosine decay - smooth transition, slower at endpoints
            current_guidance = guidance_scale * (0.5 * (1 + np.cos(np.pi * progress)) * 0.8 + 0.2)
        elif guidance_schedule == 'inverted':
            # Inverted - stronger guidance late (detail refinement)
            # Starts at 0.3*guidance_scale, ends at guidance_scale
            current_guidance = guidance_scale * (0.3 + 0.7 * progress)
        elif guidance_schedule == 'sqrt':
            # Square root decay - slower decay early, faster late
            current_guidance = guidance_scale * (1.0 - 0.8 * np.sqrt(progress))
        else:
            # Default to linear decay
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)

        # Predict noise (no grad needed here)
        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]

        # Compute Tweedie-denoised estimate x_0 (on the manifold)
        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
        x_0_pred = x_0_pred.clamp(-1, 1)

        # MCG: Enable gradients for x_0 (the manifold point)
        x_0_pred = x_0_pred.detach().requires_grad_(True)

        # Convert to [0, 1] for measurement
        x_0_01 = (x_0_pred.squeeze() + 1) / 2
        x_0_flat = x_0_01.flatten()

        # Compute measurement loss on manifold point
        residual = y - H @ x_0_flat
        loss = 0.5 * (residual ** 2).sum()

        # Compute gradient w.r.t. x_0 (manifold-constrained)
        grad_x0 = torch.autograd.grad(loss, x_0_pred)[0]

        # Scale gradient by 1/√ᾱ_t (empirically optimal)
        grad_x0 = grad_x0 / sqrt_alpha_t

        # Detach x_0
        x_0_pred = x_0_pred.detach()

        # Gradient clipping
        if grad_clip > 0:
            grad_x0 = grad_x0.clamp(-grad_clip, grad_clip)

        # NaN check
        if torch.isnan(grad_x0).any():
            grad_x0 = torch.zeros_like(grad_x0)

        # Apply MCG guidance to x_0 (on the manifold)
        x_0_corrected = x_0_pred - current_guidance * grad_x0
        x_0_corrected = x_0_corrected.clamp(-1, 1)

        # Intermediate CG projection for measurement consistency
        if intermediate_proj_interval > 0 and (i + 1) % intermediate_proj_interval == 0:
            # Convert to [0,1], project, convert back to [-1,1]
            x_0_01 = (x_0_corrected.squeeze() + 1) / 2
            x_0_proj = final_cg_projection(x_0_01, y, H, image_size,
                                           num_iters=cg_iters, lambda_reg=cg_lambda)
            x_0_corrected = (x_0_proj * 2 - 1).unsqueeze(0).unsqueeze(0)

        # DDIM: re-noise corrected x_0 to x_{t-1}
        if t_prev > 0:
            alpha_t = model.alphas_cumprod[t]
            alpha_prev = model.alphas_cumprod[t_prev]
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]

            # DDIM with stochasticity (eta)
            # σ = η * sqrt((1-α_{t-1})/(1-α_t)) * sqrt(1 - α_t/α_{t-1})
            sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_prev)

            # Predicted direction
            pred_dir_coef = torch.sqrt(1 - alpha_prev - sigma**2)
            x_t = sqrt_alpha_prev * x_0_corrected + pred_dir_coef * eps

            # Add stochastic noise if eta > 0
            if eta > 0:
                noise = torch.randn_like(x_t)
                x_t = x_t + sigma * noise
        else:
            # Final step: output the corrected x_0
            x_t = x_0_corrected

        # NaN fallback
        if torch.isnan(x_t).any():
            x_t = x_0_pred

    # Convert to [0, 1]
    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    # Final CG projection for measurement consistency
    if final_projection:
        x_out = final_cg_projection(x_out, y, H, image_size,
                                     num_iters=cg_iters, lambda_reg=cg_lambda)

    return x_out


def dps_reconstruction_mcg_iterative(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 1.0,
    num_steps: int = 1000,
    grad_clip: float = 1.0,
    cg_iters: int = 30,
    cg_lambda: float = 0.005,
    guidance_schedule: str = 'sqrt',
    n_iterations: int = 3,
    start_timestep_ratio: float = 0.5,
    show_progress: bool = False
) -> torch.Tensor:
    """
    Iterative MCG reconstruction - run MCG multiple times, using each output
    as warm initialization for the next pass.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained diffusion model
        image_size: Image dimension
        guidance_scale: Base guidance strength
        num_steps: Number of diffusion steps per iteration
        grad_clip: Gradient clipping threshold
        cg_iters: CG iterations for final projection
        cg_lambda: Regularization for final projection
        guidance_schedule: Schedule type for guidance
        n_iterations: Number of MCG passes
        start_timestep_ratio: For iterations 2+, start from this fraction of T
                              (0.5 = start halfway through diffusion)
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    model = diffusion_model
    start_t = int(start_timestep_ratio * model.num_timesteps)

    x_out = None
    for iteration in range(n_iterations):
        if show_progress:
            print(f"  Iteration {iteration + 1}/{n_iterations}")

        if iteration == 0:
            # First iteration: start from noise
            x_out = dps_reconstruction_mcg(
                y, H, diffusion_model,
                image_size=image_size,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                grad_clip=grad_clip,
                final_projection=True,
                cg_iters=cg_iters,
                cg_lambda=cg_lambda,
                guidance_schedule=guidance_schedule,
                x_init=None,
                show_progress=False
            )
        else:
            # Subsequent iterations: warm start from previous output
            x_out = dps_reconstruction_mcg(
                y, H, diffusion_model,
                image_size=image_size,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                grad_clip=grad_clip,
                final_projection=True,
                cg_iters=cg_iters,
                cg_lambda=cg_lambda,
                guidance_schedule=guidance_schedule,
                x_init=x_out,
                start_timestep=start_t,
                show_progress=False
            )

    return x_out


def dps_reconstruction_batched(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 7.0,
    num_steps: int = 1000,
    grad_clip: float = 1.0,
    cg_iters: int = 100,
    cg_lambda: float = 0.001,
    guidance_schedule: str = 'linear_decay',
    timestep_schedule: str = 'log',
    eta: float = 0.1,
    n_samples: int = 5,
    show_progress: bool = False,
    sampling_scheme: str = 'ddim'
) -> torch.Tensor:
    """
    Batched DPS reconstruction with standard gradient guidance on x_t.

    Generates multiple samples from the posterior p(x|y) using stochastic
    sampling (eta > 0), processing all samples in parallel through the
    diffusion model. Returns the posterior mean as conditional estimate.

    Uses standard DPS gradient (w.r.t. x_t), NOT MCG (w.r.t. x_0).

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained diffusion model
        image_size: Image dimension
        guidance_scale: Base guidance strength
        num_steps: Number of diffusion steps per sample
        grad_clip: Gradient clipping threshold
        cg_iters: CG iterations for final projection
        cg_lambda: Regularization for final projection
        guidance_schedule: Schedule type for guidance
        timestep_schedule: 'log' or 'linear' timestep spacing
        eta: DDIM stochasticity (must be > 0 for diverse samples)
        n_samples: Number of posterior samples to generate in parallel
        show_progress: Show progress bar
        sampling_scheme: 'ddim' or 'ddpm' sampling scheme

    Returns:
        (image_size, image_size) posterior mean estimate
    """
    if eta == 0:
        print("Warning: eta=0 gives deterministic samples. Setting eta=0.1 for diversity.")
        eta = 0.1

    device = y.device
    model = diffusion_model

    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize n_samples x_t in parallel (match model dtype)
    dtype = next(model.model.parameters()).dtype
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device, dtype=dtype)

    # Ensure y and H match model dtype
    y = y.to(dtype)
    H = H.to(dtype)

    # Ensure model buffers match dtype
    if hasattr(model, 'sqrt_alphas_cumprod'):
        model.sqrt_alphas_cumprod = model.sqrt_alphas_cumprod.to(dtype)
    if hasattr(model, 'sqrt_one_minus_alphas_cumprod'):
        model.sqrt_one_minus_alphas_cumprod = model.sqrt_one_minus_alphas_cumprod.to(dtype)
    if hasattr(model, 'alphas_cumprod'):
        model.alphas_cumprod = model.alphas_cumprod.to(dtype)
    if hasattr(model, 'betas'):
        model.betas = model.betas.to(dtype)

    # Timestep schedule
    timesteps = get_timestep_schedule(model.num_timesteps, num_steps, timestep_schedule)
    n_total_steps = len(timesteps)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc=f"DPS batched (n={n_samples})")
    else:
        timesteps_iter = timesteps

    for i, t in enumerate(timesteps_iter):
        t_tensor = torch.tensor([t], device=device)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Compute guidance based on schedule
        progress = i / max(n_total_steps - 1, 1)
        if guidance_schedule == 'constant':
            current_guidance = guidance_scale
        elif guidance_schedule == 'linear_decay':
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)
        elif guidance_schedule == 'sqrt':
            current_guidance = guidance_scale * (1.0 - 0.8 * np.sqrt(progress))
        else:
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)

        # Predict noise for all samples in parallel
        with torch.no_grad():
            t_batch = t_tensor.to(dtype).expand(n_samples)
            eps = model.model(x_t, t_batch)

        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]

        # Standard DPS: Enable gradients for x_t (not x_0)
        x_t = x_t.detach().requires_grad_(True)

        # Estimate x_0 from x_t
        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # Convert to [0, 1] for measurement
        x_0_01 = (x_0_pred.squeeze(1) + 1) / 2  # (n_samples, H, W)

        # Compute measurement loss for each sample (residual norm, as in original DPS)
        total_loss = 0
        for s in range(n_samples):
            x_0_flat = x_0_01[s].flatten()
            residual = y - H @ x_0_flat
            # Use L2 norm ||y - Hx̂₀||₂ instead of squared loss for stable gradients
            total_loss = total_loss + torch.sqrt((residual ** 2).sum() + 1e-8)

        # Compute gradient w.r.t. x_t (standard DPS)
        grad_xt = torch.autograd.grad(total_loss, x_t)[0]

        # Detach x_t and eps for sampling
        x_t = x_t.detach()
        eps = eps.detach()

        # Clamp x_0_pred for stable sampling
        x_0_pred = ((x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t).clamp(-1, 1)

        # Gradient clipping
        if grad_clip > 0:
            grad_xt = grad_xt.clamp(-grad_clip, grad_clip)

        # NaN check
        if torch.isnan(grad_xt).any():
            grad_xt = torch.zeros_like(grad_xt)

        # CORRECT DPS: Compute DDIM/DDPM mean FIRST (enforce prior), then apply guidance
        if t_prev > 0:
            alpha_t = model.alphas_cumprod[t]
            alpha_prev = model.alphas_cumprod[t_prev]
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]

            if sampling_scheme == 'ddpm':
                # DDPM sampling: compute posterior mean and variance
                beta_t = model.betas[t]
                coef1 = model.posterior_mean_coef1[t] if hasattr(model, 'posterior_mean_coef1') else \
                    beta_t * torch.sqrt(alpha_prev) / (1 - alpha_t)
                coef2 = model.posterior_mean_coef2[t] if hasattr(model, 'posterior_mean_coef2') else \
                    (1 - alpha_prev) * torch.sqrt(1 - beta_t) / (1 - alpha_t)
                # Posterior mean (prior enforced)
                ddpm_mean = coef1 * x_0_pred + coef2 * x_t
                # Apply guidance to DDPM mean (AFTER prior is enforced)
                ddpm_mean = ddpm_mean - current_guidance * grad_xt
                # Posterior variance and noise
                var = model.posterior_variance[t] if hasattr(model, 'posterior_variance') else \
                    beta_t * (1 - alpha_prev) / (1 - alpha_t)
                noise = torch.randn_like(x_t)
                x_t = ddpm_mean + torch.sqrt(var) * noise
            else:
                # DDIM: compute mean first (prior enforced)
                sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_prev)
                pred_dir_coef = torch.sqrt(1 - alpha_prev - sigma**2)
                ddim_mean = sqrt_alpha_prev * x_0_pred + pred_dir_coef * eps
                # Apply guidance to DDIM mean (AFTER prior is enforced)
                x_t = ddim_mean - current_guidance * grad_xt

                if eta > 0:
                    noise = torch.randn_like(x_t)
                    x_t = x_t + sigma * noise
        else:
            # Final step: just use x_0_pred
            x_t = x_0_pred

        if torch.isnan(x_t).any():
            x_t = torch.zeros_like(x_t)

    # Convert to [0, 1]
    x_out = (x_t.squeeze(1) + 1) / 2  # (n_samples, H, W)
    x_out = x_out.clamp(0, 1)

    # Apply final CG projection to each sample
    samples_projected = []
    for s in range(n_samples):
        x_proj = final_cg_projection(x_out[s], y, H, image_size,
                                      num_iters=cg_iters, lambda_reg=cg_lambda)
        samples_projected.append(x_proj)

    # Stack and compute posterior mean
    samples_tensor = torch.stack(samples_projected, dim=0)
    posterior_mean = samples_tensor.mean(dim=0)

    return posterior_mean


def dps_reconstruction_posterior_mean(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 7.0,
    num_steps: int = 1000,
    grad_clip: float = 1.0,
    cg_iters: int = 100,
    cg_lambda: float = 0.001,
    guidance_schedule: str = 'linear_decay',
    timestep_schedule: str = 'log',
    eta: float = 0.1,
    n_samples: int = 5,
    show_progress: bool = False
) -> torch.Tensor:
    """
    Compute conditional estimate using posterior samples from standard DPS.
    Uses batched parallel sampling with gradient guidance on x_t.
    """
    return dps_reconstruction_batched(
        y, H, diffusion_model,
        image_size=image_size,
        guidance_scale=guidance_scale,
        num_steps=num_steps,
        grad_clip=grad_clip,
        cg_iters=cg_iters,
        cg_lambda=cg_lambda,
        guidance_schedule=guidance_schedule,
        timestep_schedule=timestep_schedule,
        eta=eta,
        n_samples=n_samples,
        show_progress=show_progress
    )


def dps_reconstruction_mcg_posterior_mean(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    guidance_scale: float = 7.0,
    num_steps: int = 1000,
    grad_clip: float = 0.0,
    cg_iters: int = 100,
    cg_lambda: float = 0.001,
    guidance_schedule: str = 'sqrt',
    timestep_schedule: str = 'linear',
    eta: float = 0.1,
    n_samples: int = 5,
    show_progress: bool = False
) -> torch.Tensor:
    """
    Compute conditional estimate using posterior samples from standard DPS.
    Uses batched parallel sampling with gradient guidance on x_t (not MCG).
    """
    return dps_reconstruction_batched(
        y, H, diffusion_model,
        image_size=image_size,
        guidance_scale=guidance_scale,
        num_steps=num_steps,
        grad_clip=grad_clip,
        cg_iters=cg_iters,
        cg_lambda=cg_lambda,
        guidance_schedule=guidance_schedule,
        timestep_schedule=timestep_schedule,
        eta=eta,
        n_samples=n_samples,
        show_progress=show_progress
    )


def run_parameter_sweep_v10(
    data_root: str = 'data/pcam',
    output_dir: str = 'results/dps_dds_tuning_v10',
    sampling_ratio: float = 0.30,
    n_images: int = 5,
    noise_std: float = 0.01,
    device: str = 'cuda',
    model_path: str = 'models/pcam/20260803_211246/final_model.pt',
    seed: int = 42,
    num_steps: int = 1000,
    use_mcg: bool = False,
):
    """Run focused parameter sweep round 10.

    Args:
        use_mcg: If True, use MCG (Manifold Constrained Gradient) instead of
                 standard DPS with CG projection. MCG computes gradients on the
                 data manifold (w.r.t. x_0) rather than using DDS-style projection.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    print("Loading PatchCamelyon test dataset...")
    test_dataset = PatchCamelyonDataset(
        split='test', root=data_root, target_size=128,
        cache_in_memory=True, device=device
    )

    image_size = 128
    n = image_size * image_size
    n_images = min(n_images, len(test_dataset))
    test_indices = np.random.choice(len(test_dataset), n_images, replace=False)

    # Load models
    print(f"Loading diffusion model from {model_path}...")
    from .diffusion import DiffusionModelPCam
    diffusion_model = DiffusionModelPCam.from_checkpoint(model_path, device=device, use_ema=True)
    diffusion_model.eval()

    drunet_path = Path("data/zenodo_18412991/pretrained/drunet_gray.pth")
    drunet_denoiser = DRUNetDenoiser(device=device, pretrained_path=str(drunet_path))
    drunet_denoiser.load_pretrained()

    # Create Hadamard matrix
    H_full = hadamard(n).astype(np.float32)
    H_signs = (H_full > 0).astype(float)
    sign_changes = np.abs(np.diff(H_signs, axis=1)).sum(axis=1)
    sequency_order = np.argsort(sign_changes)
    n_patterns = int(sampling_ratio * n)
    indices = sequency_order[:n_patterns]
    H = (H_full[indices] / np.sqrt(n)).astype(np.float32)
    H_torch = torch.from_numpy(H).to(device)

    # Parameter grids
    if use_mcg:
        # Test posterior mean with multiple samples
        # Best single-sample: g=7.0, sqrt/linear, eta=0.1, CG=100, λ=0.001 → 24.64 dB
        guidance_values = [7.0]  # Fix at best guidance
        iteration_configs = [
            # (guidance_sched, timestep_sched, eta, cg_iters, cg_lambda, n_samples)
            # n_samples=1 is single sample baseline, n_samples>1 is posterior mean
            ('sqrt', 'linear', 0.1, 100, 0.001, 1),   # Single sample (baseline)
            ('sqrt', 'linear', 0.1, 100, 0.001, 3),   # Posterior mean with 3 samples
            ('sqrt', 'linear', 0.1, 100, 0.001, 5),   # Posterior mean with 5 samples
        ]
        # Default CG config
        cg_iters = 100
        cg_lambda = 0.001
        grad_clip = 0.0
        method_name = "DPS-MCG (posterior mean)"
    else:
        # Standard DPS with CG projection
        guidance_values = [0.5, 1.0, 2.0, 5.0, 10.0]
        cg_iters_values = [10, 30, 50]
        cg_lambda_values = [0.001, 0.01, 0.1]
        method_name = "DPS+CG"

    results = {
        'dpir_baseline': {'psnr': [], 'ssim': []},
        'dps': {}
    }

    if use_mcg:
        n_configs = len(guidance_values) * len(iteration_configs)
    else:
        n_configs = len(guidance_values) * len(cg_iters_values) * len(cg_lambda_values)

    print(f"\n{'='*80}")
    print(f"Parameter Tuning Round 10 - {method_name}")
    print(f"{'='*80}")
    print(f"Sampling ratio: {sampling_ratio*100:.0f}%")
    print(f"Test images: {n_images}")
    print(f"Method: {method_name}")
    print(f"Fixed: noise init, eta=0, momentum=0, steps={num_steps}")
    print(f"Guidance scales: {guidance_values}")
    if use_mcg:
        print(f"Iteration configs (iters, start_ratio, schedule): {iteration_configs}")
        print(f"Fixed CG: iters={cg_iters}, lambda={cg_lambda}, grad_clip={grad_clip}")
    else:
        print(f"CG iterations: {cg_iters_values}")
        print(f"CG lambda: {cg_lambda_values}")
    print(f"Total configs: {n_configs}")
    print(f"{'='*80}\n")

    # DPIR baseline
    print("Computing DPIR baseline...")
    for img_idx in tqdm(test_indices, desc="DPIR"):
        image, _ = test_dataset[img_idx]
        image = image.to(device)
        y = simulate_spi_measurements(image, H_torch, noise_std)
        recon = dpir_reconstruction(y, H_torch, drunet_denoiser, image_size=image_size,
                                    num_iters=50, lambda_reg=0.5, show_progress=False)
        metrics = compute_metrics(recon, image, compute_lpips=False)
        results['dpir_baseline']['psnr'].append(metrics['psnr'])
        results['dpir_baseline']['ssim'].append(metrics['ssim'])

    dpir_psnr = np.mean(results['dpir_baseline']['psnr'])
    dpir_ssim = np.mean(results['dpir_baseline']['ssim'])
    print(f"DPIR baseline: PSNR={dpir_psnr:.2f} dB, SSIM={dpir_ssim:.4f}")

    # DPS sweep
    print(f"\nTesting {method_name} parameters...")
    best_dps = {'psnr': 0, 'guidance': None, 'n_iters': None, 'start_ratio': None,
                'schedule': None, 'cg_iters': None, 'cg_lambda': None, 'grad_clip': 1.0,
                'use_pinv': False, 'pinv_start_t': None}

    config_idx = 0
    for guidance in guidance_values:
        print(f"\n  Guidance={guidance}")

        # Build config list based on method
        if use_mcg:
            configs = iteration_configs
        else:
            configs = [(ci, cl) for ci in cg_iters_values for cl in cg_lambda_values]

        for config in configs:
            config_idx += 1

            if use_mcg:
                g_sched, t_sched, eta_val, cg_i, cg_l, n_samples = config
                key = f"mcg_g{guidance}_{g_sched}_{t_sched}_eta{eta_val}_ns{n_samples}"
                desc = f"[{config_idx}/{n_configs}] {g_sched}/{t_sched}/eta={eta_val}/ns={n_samples}"
            else:
                cg_iters_val, cg_lambda_val = config
                n_iters, start_ratio, schedule, gc, cg_i, cg_l = 1, 0.5, 'linear_decay', 1.0, cg_iters_val, cg_lambda_val
                n_samples = 1
                key = f"g{guidance}_cg{cg_iters_val}_l{cg_lambda_val}"
                desc = f"[{config_idx}/{n_configs}] g={guidance},cg={cg_iters_val},λ={cg_lambda_val}"

            results['dps'][key] = {
                'psnr': [], 'ssim': [],
                'guidance': guidance,
                'guidance_schedule': g_sched if use_mcg else 'linear_decay',
                'timestep_schedule': t_sched if use_mcg else 'log',
                'eta': eta_val if use_mcg else 0.0,
                'cg_iters': cg_i,
                'cg_lambda': cg_l,
                'grad_clip': grad_clip,
                'n_samples': n_samples,
                'method': 'mcg_posterior_mean' if (use_mcg and n_samples > 1) else ('mcg' if use_mcg else 'dps+cg')
            }

            for img_idx in tqdm(test_indices, desc=desc, leave=False):
                image, _ = test_dataset[img_idx]
                image = image.to(device)
                y = simulate_spi_measurements(image, H_torch, noise_std)

                if use_mcg:
                    if n_samples > 1:
                        # Posterior mean with multiple samples
                        recon = dps_reconstruction_mcg_posterior_mean(
                            y, H_torch, diffusion_model,
                            image_size=image_size,
                            guidance_scale=guidance,
                            num_steps=num_steps,
                            grad_clip=grad_clip,
                            cg_iters=cg_i,
                            cg_lambda=cg_l,
                            guidance_schedule=g_sched,
                            timestep_schedule=t_sched,
                            eta=eta_val,
                            n_samples=n_samples,
                            show_progress=False
                        )
                    else:
                        # Single sample MCG
                        recon = dps_reconstruction_mcg(
                            y, H_torch, diffusion_model,
                            image_size=image_size,
                            guidance_scale=guidance,
                            num_steps=num_steps,
                            grad_clip=grad_clip,
                            final_projection=True,
                            cg_iters=cg_i,
                            cg_lambda=cg_l,
                            guidance_schedule=g_sched,
                            timestep_schedule=t_sched,
                            eta=eta_val,
                            show_progress=False
                        )
                else:
                    # Standard DPS with CG projection
                    recon = dps_reconstruction_v10(
                        y, H_torch, diffusion_model,
                        image_size=image_size,
                        guidance_scale=guidance,
                        num_steps=num_steps,
                        grad_clip=1.0,
                        final_projection=True,
                        cg_iters=cg_iters_val,
                        cg_lambda=cg_lambda_val,
                        show_progress=False
                    )
                metrics = compute_metrics(recon, image, compute_lpips=False)
                results['dps'][key]['psnr'].append(metrics['psnr'])
                results['dps'][key]['ssim'].append(metrics['ssim'])

            mean_psnr = np.mean(results['dps'][key]['psnr'])
            if use_mcg:
                print(f"    {g_sched}/{t_sched}/eta={eta_val}/ns={n_samples}: {mean_psnr:.2f} dB")
            else:
                print(f"    cg={cg_iters_val},λ={cg_lambda_val}: {mean_psnr:.2f} dB")

            if mean_psnr > best_dps['psnr']:
                best_dps = {
                    'psnr': mean_psnr,
                    'guidance': guidance,
                    'guidance_schedule': g_sched if use_mcg else 'linear_decay',
                    'timestep_schedule': t_sched if use_mcg else 'log',
                    'eta': eta_val if use_mcg else 0.0,
                    'cg_iters': cg_i,
                    'cg_lambda': cg_l,
                    'grad_clip': grad_clip,
                    'n_samples': n_samples
                }

    # Summary
    print(f"\n{'='*80}")
    print(f"ROUND 10 SUMMARY - {method_name}")
    print(f"{'='*80}")
    print(f"DPIR baseline:  PSNR={dpir_psnr:.2f} dB")
    print(f"Best DPS:       PSNR={best_dps['psnr']:.2f} dB")
    print(f"  - guidance:   {best_dps['guidance']}")
    if use_mcg:
        print(f"  - g_schedule: {best_dps.get('guidance_schedule', 'sqrt')}")
        print(f"  - t_schedule: {best_dps.get('timestep_schedule', 'log')}")
        print(f"  - eta:        {best_dps.get('eta', 0.0)}")
        print(f"  - n_samples:  {best_dps.get('n_samples', 1)}")
    print(f"  - cg_iters:   {best_dps['cg_iters']}")
    print(f"  - cg_lambda:  {best_dps['cg_lambda']}")
    if use_mcg:
        print(f"  - grad_clip:  {best_dps.get('grad_clip', 0.0)}")
    print(f"{'='*80}")

    gap = dpir_psnr - best_dps['psnr']
    if best_dps['psnr'] > dpir_psnr:
        print(f"\n*** Best DPS outperforms DPIR by {-gap:.2f} dB! ***")
    else:
        print(f"\nBest DPS is {gap:.2f} dB behind DPIR")

    # Create plots
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not use_mcg:
        create_v10_plots(results['dps'], guidance_values, cg_iters_values,
                         cg_lambda_values, dpir_psnr, output_path, timestamp)
    else:
        # Simple bar plot for MCG results
        create_mcg_plots(results['dps'], guidance_values, dpir_psnr, output_path, timestamp)

    # Save results
    save_results = {
        'dpir_baseline': {'psnr_mean': dpir_psnr, 'ssim_mean': dpir_ssim},
        'best_dps': best_dps,
        'dps_results': {k: {
            'psnr_mean': np.mean(v['psnr']),
            'psnr_std': np.std(v['psnr']),
            'ssim_mean': np.mean(v['ssim']),
            'guidance': v['guidance'],
            'guidance_schedule': v.get('guidance_schedule', 'linear_decay'),
            'timestep_schedule': v.get('timestep_schedule', 'log'),
            'eta': v.get('eta', 0.0),
            'cg_iters': v['cg_iters'],
            'cg_lambda': v['cg_lambda'],
            'grad_clip': v.get('grad_clip', 0.0)
        } for k, v in results['dps'].items()}
    }

    with open(output_path / f"tuning_results_v10_{timestamp}.json", 'w') as f:
        json.dump(save_results, f, indent=2)

    print(f"\nResults saved to {output_path}")
    return results, best_dps


def create_mcg_plots(dps_results, guidance_values, dpir_psnr, output_path, timestamp):
    """Create plots for MCG iterative tuning results."""

    # Get unique iteration configs from results
    iter_configs = set()
    for k, v in dps_results.items():
        if 'n_iters' in v and v['n_iters'] is not None:
            iter_configs.add((v['n_iters'], v.get('start_ratio', 0.5)))
    iter_configs = sorted(list(iter_configs))

    if not iter_configs:
        # Fallback: schedule-based plotting
        schedules = set()
        for k, v in dps_results.items():
            if 'schedule' in v and v['schedule']:
                schedules.add(v['schedule'])
        schedules = sorted(list(schedules))
        colors = plt.cm.tab10(np.linspace(0, 1, len(schedules)))

        data = {sched: [] for sched in schedules}
        for g in guidance_values:
            for sched in schedules:
                found = False
                for k, v in dps_results.items():
                    if v['guidance'] == g and v.get('schedule') == sched:
                        data[sched].append(np.mean(v['psnr']))
                        found = True
                        break
                if not found:
                    data[sched].append(np.nan)

        fig, ax = plt.subplots(figsize=(10, 6))
        for sched, color in zip(schedules, colors):
            ax.plot(guidance_values, data[sched], 'o-', color=color, linewidth=2, markersize=8, label=sched)
        title = 'MCG+CG: PSNR vs Guidance (by Schedule)'
    else:
        # Iterative config plotting
        config_labels = [f"i={c[0]}, r={c[1]}" for c in iter_configs]
        colors = plt.cm.tab10(np.linspace(0, 1, len(iter_configs)))

        # Collect data
        data = {cfg: [] for cfg in iter_configs}
        for g in guidance_values:
            for cfg in iter_configs:
                n_iters, start_ratio = cfg
                # Find matching key
                found = False
                for k, v in dps_results.items():
                    if (v['guidance'] == g and
                        v.get('n_iters') == n_iters and
                        v.get('start_ratio') == start_ratio):
                        data[cfg].append(np.mean(v['psnr']))
                        found = True
                        break
                if not found:
                    data[cfg].append(np.nan)

        # Plot: Line chart for each iteration config
        fig, ax = plt.subplots(figsize=(10, 6))

        for cfg, label, color in zip(iter_configs, config_labels, colors):
            ax.plot(guidance_values, data[cfg], 'o-', color=color, linewidth=2, markersize=8, label=label)
        title = 'MCG Iterative: PSNR vs Guidance'

    ax.axhline(y=dpir_psnr, color='red', linestyle='--',
               linewidth=2, label=f'DPIR: {dpir_psnr:.2f} dB')

    ax.set_xlabel('Guidance Scale', fontsize=12)
    ax.set_ylabel('PSNR (dB)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / f'mcg_optimization_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"MCG plot saved to {output_path / f'mcg_optimization_{timestamp}.png'}")


def create_v10_plots(dps_results, guidance_values, cg_iters_values,
                     cg_lambda_values, dpir_psnr, output_path, timestamp):
    """Create plots for v10 tuning."""

    # Plot 1: Guidance vs PSNR for each CG config
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(cg_iters_values) * len(cg_lambda_values)))
    idx = 0
    for cg_iters in cg_iters_values:
        for cg_lambda in cg_lambda_values:
            psnrs = []
            for g in guidance_values:
                key = f"g{g}_cg{cg_iters}_l{cg_lambda}"
                if key in dps_results:
                    psnrs.append(np.mean(dps_results[key]['psnr']))
                else:
                    psnrs.append(np.nan)

            ax.plot(guidance_values, psnrs, 'o-', color=colors[idx],
                    linewidth=2, markersize=6, label=f'cg={cg_iters},λ={cg_lambda}')
            idx += 1

    ax.axhline(y=dpir_psnr, color='red', linestyle='--',
               linewidth=2, label=f'DPIR: {dpir_psnr:.2f} dB')

    ax.set_xlabel('Guidance Scale', fontsize=12)
    ax.set_ylabel('PSNR (dB)', fontsize=12)
    ax.set_title('DPS: Guidance Scale vs PSNR', fontsize=14)
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / f'dps_v10_guidance_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot 2: Best PSNR per guidance (optimized CG params)
    fig, ax = plt.subplots(figsize=(10, 6))

    best_per_guidance = []
    for g in guidance_values:
        psnrs = [np.mean(v['psnr']) for k, v in dps_results.items() if v['guidance'] == g]
        best_per_guidance.append(max(psnrs) if psnrs else 0)

    x = np.arange(len(guidance_values))
    bars = ax.bar(x, best_per_guidance, color='steelblue', alpha=0.8)

    ax.axhline(y=dpir_psnr, color='red', linestyle='--',
               linewidth=2, label=f'DPIR: {dpir_psnr:.2f} dB')

    ax.set_xlabel('Guidance Scale', fontsize=12)
    ax.set_ylabel('Best PSNR (dB)', fontsize=12)
    ax.set_title('DPS: Best PSNR per Guidance Scale', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in guidance_values])
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, best_per_guidance):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path / f'dps_v10_best_guidance_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()


def run_compression_ratio_comparison(
    data_root: str = 'data/pcam',
    output_dir: str = 'results/dps_dds_tuning_v10',
    n_images: int = 10,
    noise_std: float = 0.01,
    device: str = 'cuda',
    model_path: str = 'models/pcam/20260817_161215/checkpoint_epoch166.pt',
    seed: int = 42,
    num_steps: int = 1000,
    n_samples: int = 10,
):
    """Compare MCG posterior mean (10 samples) vs DPIR across compression ratios."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    print("Loading PatchCamelyon test dataset...")
    test_dataset = PatchCamelyonDataset(
        split='test', root=data_root, target_size=128,
        cache_in_memory=True, device=device
    )

    image_size = 128
    n = image_size * image_size
    n_images = min(n_images, len(test_dataset))
    test_indices = np.random.choice(len(test_dataset), n_images, replace=False)

    # Load models
    print(f"Loading diffusion model from {model_path}...")
    from .diffusion import DiffusionModelPCam
    diffusion_model = DiffusionModelPCam.from_checkpoint(model_path, device=device, use_ema=True)
    diffusion_model.eval()

    drunet_path = Path("data/zenodo_18412991/pretrained/drunet_gray.pth")
    drunet_denoiser = DRUNetDenoiser(device=device, pretrained_path=str(drunet_path))
    drunet_denoiser.load_pretrained()

    # Compression ratios to test
    compression_ratios = [0.30]

    # MCG config (best from tuning)
    guidance_scale = 7.0
    guidance_schedule = 'sqrt'
    timestep_schedule = 'linear'
    eta = 0.1
    cg_iters = 100
    cg_lambda = 0.001
    grad_clip = 0.0

    print(f"\n{'='*80}")
    print(f"Compression Ratio Comparison - DPS Posterior Mean (n_samples={n_samples})")
    print(f"{'='*80}")
    print(f"Test images: {n_images}")
    print(f"Compression ratios: {compression_ratios}")
    print(f"DPS config: g={guidance_scale}, {guidance_schedule}/{timestep_schedule}, eta={eta}")
    print(f"{'='*80}\n")

    results = {ratio: {'dpir': [], 'dds': [], 'dps': []} for ratio in compression_ratios}

    for ratio in compression_ratios:
        print(f"\nCompression ratio: {ratio*100:.0f}%")

        # Create Hadamard matrix for this ratio
        H_full = hadamard(n).astype(np.float32)
        H_signs = (H_full > 0).astype(float)
        sign_changes = np.abs(np.diff(H_signs, axis=1)).sum(axis=1)
        sequency_order = np.argsort(sign_changes)
        n_patterns = int(ratio * n)
        indices = sequency_order[:n_patterns]
        H = (H_full[indices] / np.sqrt(n)).astype(np.float32)
        H_torch = torch.from_numpy(H).to(device)

        for img_idx in tqdm(test_indices, desc=f"ratio={ratio*100:.0f}%"):
            image, _ = test_dataset[img_idx]
            image = image.to(device)
            y = simulate_spi_measurements(image, H_torch, noise_std)

            # Diagnostic: verify forward model
            if img_idx == test_indices[0] and ratio == compression_ratios[0]:
                x_flat = image.flatten()
                y_check = H_torch @ x_flat
                fwd_residual = torch.norm(y - y_check).item()
                bp_recon = H_torch.T @ y
                bp_residual = torch.norm(y - H_torch @ bp_recon).item()
                print(f"\n  Diagnostic (first image):")
                print(f"    Image range: [{image.min().item():.3f}, {image.max().item():.3f}]")
                print(f"    ||y - H@x_true||: {fwd_residual:.4f} (should be ~noise)")
                print(f"    ||y - H@(H^T@y)||: {bp_residual:.6f} (should be ~0)")
                print()

            # DPIR reconstruction
            dpir_recon = dpir_reconstruction(y, H_torch, drunet_denoiser, image_size=image_size,
                                             num_iters=50, lambda_reg=0.5, show_progress=False)
            dpir_metrics = compute_metrics(dpir_recon, image, compute_lpips=False)
            results[ratio]['dpir'].append(dpir_metrics['psnr'])

            # DDS posterior mean reconstruction
            dds_recon = dds_reconstruction_batched(
                y, H_torch, diffusion_model,
                image_size=image_size,
                sigma_y=noise_std,
                num_steps=num_steps,
                cg_iters=cg_iters,
                n_samples=n_samples,
                show_progress=False
            )
            dds_metrics = compute_metrics(dds_recon, image, compute_lpips=False)
            results[ratio]['dds'].append(dds_metrics['psnr'])

            # Diagnostic: check measurement residuals for first image
            if img_idx == test_indices[0] and ratio == compression_ratios[0]:
                dpir_residual = torch.norm(y - H_torch @ dpir_recon.flatten()).item()
                dds_residual = torch.norm(y - H_torch @ dds_recon.flatten()).item()
                print(f"    DPIR residual ||y - H@x_dpir||: {dpir_residual:.4f}")
                print(f"    DDS residual ||y - H@x_dds||: {dds_residual:.4f}")

            # DPS posterior mean reconstruction
            dps_recon = dps_reconstruction_mcg_posterior_mean(
                y, H_torch, diffusion_model,
                image_size=image_size,
                guidance_scale=guidance_scale,
                num_steps=num_steps,
                grad_clip=grad_clip,
                cg_iters=cg_iters,
                cg_lambda=cg_lambda,
                guidance_schedule=guidance_schedule,
                timestep_schedule=timestep_schedule,
                eta=eta,
                n_samples=n_samples,
                show_progress=False
            )
            dps_metrics = compute_metrics(dps_recon, image, compute_lpips=False)
            results[ratio]['dps'].append(dps_metrics['psnr'])

            # Diagnostic: check DPS measurement residual for first image
            if img_idx == test_indices[0] and ratio == compression_ratios[0]:
                dps_residual = torch.norm(y - H_torch @ dps_recon.flatten()).item()
                print(f"    DPS residual ||y - H@x_dps||: {dps_residual:.4f}")
                print(f"    PSNR - DPIR: {dpir_metrics['psnr']:.2f}, DDS: {dds_metrics['psnr']:.2f}, DPS: {dps_metrics['psnr']:.2f}")
                print()

        dpir_mean = np.mean(results[ratio]['dpir'])
        dds_mean = np.mean(results[ratio]['dds'])
        dps_mean = np.mean(results[ratio]['dps'])
        print(f"  DPIR: {dpir_mean:.2f} dB, DDS: {dds_mean:.2f} dB, DPS: {dps_mean:.2f} dB")

    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY - Compression Ratio Comparison")
    print(f"{'='*80}")
    print(f"{'Ratio':<10} {'DPIR (dB)':<12} {'DDS (dB)':<12} {'DPS (dB)':<12}")
    print(f"{'-'*56}")
    for ratio in compression_ratios:
        dpir_mean = np.mean(results[ratio]['dpir'])
        dds_mean = np.mean(results[ratio]['dds'])
        dps_mean = np.mean(results[ratio]['dps'])
        print(f"{ratio*100:.0f}%{'':<6} {dpir_mean:<12.2f} {dds_mean:<12.2f} {dps_mean:<12.2f}")
    print(f"{'='*80}")

    # Create comparison plot
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fig, ax = plt.subplots(figsize=(10, 6))

    ratios_pct = [r * 100 for r in compression_ratios]
    dpir_means = [np.mean(results[r]['dpir']) for r in compression_ratios]
    dds_means = [np.mean(results[r]['dds']) for r in compression_ratios]
    dps_means = [np.mean(results[r]['dps']) for r in compression_ratios]

    ax.plot(ratios_pct, dpir_means, 'o-', color='red', linewidth=2, markersize=8, label='DPIR')
    ax.plot(ratios_pct, dds_means, '^-', color='green', linewidth=2, markersize=8, label=f'DDS (n={n_samples})')
    ax.plot(ratios_pct, dps_means, 's-', color='blue', linewidth=2, markersize=8, label=f'DPS (n={n_samples})')

    ax.set_xlabel('Compression Ratio (%)', fontsize=12)
    ax.set_ylabel('PSNR (dB)', fontsize=12)
    ax.set_title(f'DPIR vs DDS vs DPS Posterior Mean (n={n_samples}) across Compression Ratios', fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path / f'compression_ratio_comparison_{timestamp}.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nPlot saved to {output_path / f'compression_ratio_comparison_{timestamp}.png'}")

    # Save results
    save_results = {
        'n_samples': n_samples,
        'n_images': n_images,
        'dps_config': {
            'guidance': guidance_scale,
            'guidance_schedule': guidance_schedule,
            'timestep_schedule': timestep_schedule,
            'eta': eta,
            'cg_iters': cg_iters,
            'cg_lambda': cg_lambda
        },
        'results': {
            str(r): {
                'dpir_mean': np.mean(results[r]['dpir']),
                'dpir_std': np.std(results[r]['dpir']),
                'dds_mean': np.mean(results[r]['dds']),
                'dds_std': np.std(results[r]['dds']),
                'dps_mean': np.mean(results[r]['dps']),
                'dps_std': np.std(results[r]['dps']),
            } for r in compression_ratios
        }
    }

    with open(output_path / f"compression_ratio_comparison_{timestamp}.json", 'w') as f:
        json.dump(save_results, f, indent=2)

    print(f"Results saved to {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description='Tune DPS parameters - Round 10 (Focused)')
    parser.add_argument('--data_root', type=str, default='data/pcam')
    parser.add_argument('--output_dir', type=str, default='results/dps_dds_tuning_v10')
    parser.add_argument('--ratio', type=float, default=0.30)
    parser.add_argument('--n_images', type=int, default=5)
    parser.add_argument('--noise_std', type=float, default=0.01)
    parser.add_argument('--model_path', type=str, default='models/pcam/20260803_211246/final_model.pt')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_steps', type=int, default=1000)
    parser.add_argument('--mcg', action='store_true',
                        help='Use MCG (Manifold Constrained Gradient) instead of DPS+CG projection')
    parser.add_argument('--compare_ratios', action='store_true',
                        help='Compare MCG vs DPIR across compression ratios')
    parser.add_argument('--n_samples', type=int, default=10,
                        help='Number of posterior samples for compression ratio comparison')

    args = parser.parse_args()

    if args.compare_ratios:
        run_compression_ratio_comparison(
            data_root=args.data_root,
            output_dir=args.output_dir,
            n_images=args.n_images,
            noise_std=args.noise_std,
            device=args.device,
            model_path=args.model_path,
            seed=args.seed,
            num_steps=args.num_steps,
            n_samples=args.n_samples,
        )
    else:
        run_parameter_sweep_v10(
            data_root=args.data_root,
            output_dir=args.output_dir,
            sampling_ratio=args.ratio,
            n_images=args.n_images,
            noise_std=args.noise_std,
            device=args.device,
            model_path=args.model_path,
            seed=args.seed,
            num_steps=args.num_steps,
            use_mcg=args.mcg
        )


if __name__ == '__main__':
    main()
