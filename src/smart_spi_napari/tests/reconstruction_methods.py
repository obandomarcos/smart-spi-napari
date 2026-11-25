"""
Reconstruction methods for Single-Pixel Imaging comparison.

Methods implemented:
1. Backprojection (H^T y)
2. Ridge Regression (Tikhonov)
3. Total Variation (TV) minimization
4. DRUNet plug-and-play denoiser
5. DPIR (Deep Plug-and-Play Image Restoration)
6. DPS (Diffusion Posterior Sampling) - gradient w.r.t. x_t
7. DPS-MCG (Manifold Constrained Gradient) - gradient w.r.t. x_0 (on manifold)
8. DDS (Denoising Diffusion Sampling / DDNM-style) - range-null projection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Callable
from tqdm import tqdm


# =============================================================================
# 1. Backprojection
# =============================================================================

def backprojection(
    y: torch.Tensor,
    H: torch.Tensor,
    image_size: int = 128
) -> torch.Tensor:
    """
    Backprojection reconstruction: x = H^T y.

    For normalized Hadamard (entries ±1/√n) with orthonormal rows:
    - H @ H^T = I (rows are orthonormal)
    - Pseudoinverse: H^+ = H^T
    - Minimum norm solution: x = H^T @ y

    No scaling factor needed because rows are orthonormal.
    This gives the projection of the true x onto the row space of H.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix (selected Hadamard rows, normalized)
        image_size: Image dimension (128 for 128x128)

    Returns:
        (image_size, image_size) reconstructed image
    """
    # Backprojection: x = H^T @ y
    # For orthonormal rows, this is the pseudoinverse solution
    x = H.T @ y

    # Clamp to valid image range [0, 1]
    # x = x.clamp(0, 1)

    return x.reshape(image_size, image_size)


# =============================================================================
# 2. Ridge Regression (Tikhonov)
# =============================================================================

@torch.no_grad()
def power_iteration(A, n_iter=100):
    """Estimate the dominant eigenvalue and eigenvector."""
    v = torch.randn(A.shape[:-1], dtype=A.dtype, device=A.device)
    tiny = torch.finfo(A.real.dtype).tiny

    def normalize(x):
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return x / norm.clamp_min(tiny)

    v = normalize(v)

    for _ in range(n_iter):
        Av = (A @ v.unsqueeze(-1)).squeeze(-1)
        v = normalize(Av)

    Av = (A @ v.unsqueeze(-1)).squeeze(-1)
    eigenvalue = (v.conj() * Av).sum(dim=-1)
    residual = torch.linalg.vector_norm(
        Av - eigenvalue.unsqueeze(-1) * v, dim=-1
    )

    return eigenvalue.real, v, residual  # Assumes A is Hermitian
    
def ridge_regression(
    y: torch.Tensor,
    H: torch.Tensor,
    image_size: int = 128,
    lambda_reg: float = 0.01,
    num_iters: int = 100
) -> torch.Tensor:
    """
    Ridge regression via conjugate gradient (memory efficient).

    Solves: (H^T H + λI) x = H^T y
    Using CG iteration (doesn't form H^T H explicitly).

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        image_size: Image dimension
        lambda_reg: Regularization parameter
        num_iters: CG iterations

    Returns:
        (image_size, image_size) reconstructed image
    """
    n = image_size * image_size
    device = y.device


    # Right-hand side: H^T y
    b = H.T @ y
    lambda_max, v, residual = power_iteration(H.T@H, n_iter=100)

    # print("Estimate:", lambda_max.item())
    # print("Residual:", residual.item())
    # print("Exact:", torch.count_nonzero(torch.where(torch.linalg.eigvalsh(H.T@H) == 1.0, 1, 0)))
    # Matrix-vector product: (H^T H + λI) x
    def matvec(x):
        return H.T @ (H @ x) + lambda_reg * x
    
    # Conjugate gradient
    x = torch.zeros(n, device=device)
    r = b - matvec(x)
    p = r.clone()
    rsold = (r * r).sum()

    for _ in range(num_iters):
        Ap = matvec(p)
        alpha = rsold / ((p * Ap).sum() + 1e-10)
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = (r * r).sum()
        if torch.sqrt(rsnew) < 1e-8:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    
    # x.clamp_(0, 1)

    return x.reshape(image_size, image_size)


# =============================================================================
# 3. Total Variation (TV) Minimization
# =============================================================================

def tv_norm(x: torch.Tensor) -> torch.Tensor:
    """Compute isotropic total variation norm."""
    # x: (H, W)
    dx = x[:, 1:] - x[:, :-1]  # Horizontal gradient
    dy = x[1:, :] - x[:-1, :]  # Vertical gradient

    # Pad to same size
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))

    # Isotropic TV
    return torch.sqrt(dx**2 + dy**2 + 1e-8).sum()


def tv_reconstruction(
    y: torch.Tensor,
    H: torch.Tensor,
    image_size: int = 128,
    lambda_tv: float = 0.001,
    num_iters: int = 500,
    lr: float = 0.01,
    show_progress: bool = True
) -> torch.Tensor:
    """
    Total Variation regularized reconstruction via gradient descent.

    Minimizes: ||y - Hx||^2 + λ * TV(x)

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        image_size: Image dimension
        lambda_tv: TV regularization weight
        num_iters: Number of optimization iterations
        lr: Learning rate
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    n = image_size * image_size

    # Initialize with backprojection
    x = backprojection(y, H, image_size).flatten()
    x = x.clone().requires_grad_(True)

    optimizer = torch.optim.Adam([x], lr=lr)

    iterator = range(num_iters)
    if show_progress:
        iterator = tqdm(iterator, desc="TV optimization")

    for _ in iterator:
        optimizer.zero_grad()

        # Data fidelity
        x_img = x.reshape(image_size, image_size)
        residual = y - H @ x
        data_loss = 0.5 * (residual ** 2).sum()

        # TV regularization
        tv_loss = lambda_tv * tv_norm(x_img)

        loss = data_loss + tv_loss
        loss.backward()
        optimizer.step()

        # Clamp to valid range

    return x.detach().reshape(image_size, image_size)


# =============================================================================
# 4. DRUNet Denoiser (for PnP methods)
# =============================================================================

class DRUNetDenoiser(nn.Module):
    """
    Wrapper for DRUNet denoiser.

    DRUNet takes noise level as input channel, enabling noise-adaptive denoising.
    Uses pretrained weights from DPIR.
    """

    def __init__(self, device: str = 'cuda', pretrained_path: Optional[str] = None):
        super().__init__()
        self.device = device
        self.model = None
        self.pretrained_path = pretrained_path

    def load_pretrained(self):
        """Load pretrained DRUNet weights."""
        if self.model is not None:
            return

        # Try to import and load DRUNet
        try:
            from .drunet import UNetRes as DRUNet
            self.model = DRUNet(in_nc=2, out_nc=1, nc=[64, 128, 256, 512],
                               nb=4, act_mode='R', downsample_mode='strideconv',
                               upsample_mode='convtranspose')

            if self.pretrained_path:
                state_dict = torch.load(self.pretrained_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state_dict, strict=True)
                print(f"Loaded DRUNet weights from {self.pretrained_path}")
            else:
                print("Warning: No pretrained DRUNet weights loaded")

            self.model = self.model.to(self.device)
            self.model.eval()

        except ImportError:
            print("DRUNet not available. Using simple CNN denoiser instead.")
            self.model = SimpleCNNDenoiser().to(self.device)
            self.model.eval()

    def forward(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        Denoise image with given noise level.

        Args:
            x: (B, 1, H, W) or (H, W) noisy image
            sigma: Noise standard deviation (0-1 scale)

        Returns:
            Denoised image
        """
        self.load_pretrained()

        # Handle input shape
        squeeze_batch = False
        squeeze_channel = False

        if x.dim() == 2:
            x = x.unsqueeze(0).unsqueeze(0)
            squeeze_batch = True
            squeeze_channel = True
        elif x.dim() == 3:
            x = x.unsqueeze(0)
            squeeze_batch = True

        B, C, H, W = x.shape

        # Create noise level map
        noise_map = torch.full((B, 1, H, W), sigma, device=x.device)

        # Concatenate image and noise map
        x_input = torch.cat([x, noise_map], dim=1)

        with torch.no_grad():
            x_denoised = self.model(x_input)

        if squeeze_batch:
            x_denoised = x_denoised.squeeze(0)
        if squeeze_channel:
            x_denoised = x_denoised.squeeze(0)

        return x_denoised


class SimpleCNNDenoiser(nn.Module):
    """Simple CNN denoiser as fallback."""

    def __init__(self, channels: int = 64, num_layers: int = 8):
        super().__init__()

        layers = [nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers.extend([
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ])
        layers.append(nn.Conv2d(channels, 1, 3, padding=1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, H, W) - image + noise map
        return x[:, :1] - self.net(x)  # Residual learning


# =============================================================================
# 5. DPIR (Deep Plug-and-Play Image Restoration)
# =============================================================================

def dpir_reconstruction(
    y: torch.Tensor,
    H: torch.Tensor,
    denoiser: Callable,
    image_size: int = 128,
    sigma_y: float = 0.01,
    num_iters: int = 100,
    lambda_reg: float = 1.0,
    sigma_schedule: str = 'linear',
    cg_iters: int = 50,
    show_progress: bool = True
) -> torch.Tensor:
    """
    DPIR: Half-Quadratic Splitting with deep denoiser.

    Alternates between:
    1. Proximal data step via CG (memory efficient)
    2. Denoising step: z_k = D_σ(x_k)

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        denoiser: Denoising function D(x, sigma) -> denoised x
        image_size: Image dimension
        sigma_y: Measurement noise level
        num_iters: Number of HQS iterations
        lambda_reg: Regularization parameter
        sigma_schedule: 'linear' or 'exponential' noise schedule
        cg_iters: Conjugate gradient iterations per step
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    n = image_size * image_size

    # Initialize with backprojection (faster than ridge for init)
    z = backprojection(y, H, image_size).flatten()

    # Matrix-vector product for CG: (H^T H + λI) x
    def matvec(x):
        return H.T @ (H @ x) + lambda_reg * x

    # CG solver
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

    # Noise schedule for denoiser
    if sigma_schedule == 'linear':
        sigmas = np.linspace(0.5, 0.01, num_iters)
    else:  # exponential
        sigmas = np.logspace(np.log10(0.5), np.log10(0.01), num_iters)

    Hty = H.T @ y

    iterator = range(num_iters)
    if show_progress:
        iterator = tqdm(iterator, desc="DPIR")

    for i in iterator:
        sigma = sigmas[i]

        # Data step: solve (H^T H + λI) x = H^T y + λ z
        rhs = Hty + lambda_reg * z
        x = cg_solve(rhs, z, cg_iters)

        # Denoising step
        x_img = x.reshape(image_size, image_size)
        z_img = denoiser(x_img, sigma)
        z = z_img.flatten()

        # Clamp
        z = z.clamp(0, 1)

    return z.reshape(image_size, image_size)


# =============================================================================
# 6. DPS (Diffusion Posterior Sampling) - Optimized
# =============================================================================

def dps_reconstruction(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    guidance_scale: float = 1.0,
    lambda_tv: float = 0.0,
    num_steps: Optional[int] = 1000,
    grad_clip: float = 1.0,
    guidance_schedule: str = 'noise_level',
    n_samples: int = 10,
    show_progress: bool = True
) -> torch.Tensor:
    """
    Optimized DPS (Diffusion Posterior Sampling) reconstruction.

    CORRECT implementation: Guidance is applied to DDIM mean AFTER computing it,
    which properly enforces the diffusion prior before likelihood guidance.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained DiffusionModelPCam
        image_size: Image dimension
        sigma_y: Measurement noise level (unused, kept for API compatibility)
        guidance_scale: Base guidance strength (default: 1.0)
        lambda_tv: TV regularization weight (default: 0.0, not beneficial)
        num_steps: Number of diffusion steps (default: 1000)
        grad_clip: Gradient clipping threshold (default: 1.0)
        guidance_schedule: 'noise_level' (σ_t scaling, recommended),
                          'linear_decay', or 'constant'
        n_samples: Number of posterior samples (default: 10)
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image (posterior mean)
    """
    device = y.device
    model = diffusion_model

    # Ensure float32 for all inputs
    y = y.float()
    H = H.float()

    # Clamp num_steps to valid range
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize n_samples from noise (float32)
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device, dtype=torch.float32)

    # Create timestep schedule (linearly spaced)
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

    n_total_steps = len(timesteps)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc=f"DPS sampling (n={n_samples})")
    else:
        timesteps_iter = timesteps

    for i, t in enumerate(timesteps_iter):
        t_tensor = torch.tensor([t], device=device)

        # Determine t_prev
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Enable gradients for guidance
        x_t = x_t.detach().requires_grad_(True)

        # Predict noise for all samples (batch processing)
        t_batch = t_tensor.float().expand(n_samples)
        eps = model.model(x_t, t_batch)

        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]

        # Compute adaptive guidance scale
        progress = i / max(n_total_steps - 1, 1)
        if guidance_schedule == 'noise_level':
            # Noise-level scaling from DPS paper: ζ * σ_t
            current_guidance = guidance_scale * sqrt_one_minus_alpha_t.item()
        elif guidance_schedule == 'linear_decay':
            # Strong guidance early (structure), weak late (details)
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)
        else:
            current_guidance = guidance_scale
        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # Convert to [0, 1] for measurement (n_samples, H, W)
        x_0_01 = (x_0_pred.squeeze(1) + 1) / 2

        # Compute measurement loss for each sample (L2)
        total_loss = 0
        for s in range(n_samples):
            x_0_flat = x_0_01[s].flatten()
            residual = y - H @ x_0_flat
            total_loss = total_loss + 0.5 * (residual ** 2).sum()

            # Optional TV regularization (usually not beneficial)
            if lambda_tv > 0:
                x_0_2d = x_0_01[s]
                total_loss = total_loss + lambda_tv * tv_norm(x_0_2d)

        # Compute gradient w.r.t. x_t (no normalization - best from tuning)
        grad = torch.autograd.grad(total_loss, x_t)[0]

        # Detach for sampling step
        x_t = x_t.detach()
        eps = eps.detach()

        # Gradient clipping for stability
        if grad_clip > 0:
            grad = grad.clamp(-grad_clip, grad_clip)

        # NaN check
        if torch.isnan(grad).any():
            grad = torch.zeros_like(grad)

        # DDIM deterministic sampling step
        if t_prev > 0:
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

            x_0_pred_detached = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
            x_0_pred_detached = x_0_pred_detached.clamp(-1, 1)
            x_t = sqrt_alpha_prev * x_0_pred_detached + sqrt_one_minus_alpha_prev * eps

            # Apply guidance
            x_t = x_t - current_guidance * grad
        else:
            x_0_pred_detached = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t
            x_t = x_0_pred_detached - current_guidance * grad

        # NaN fallback
        if torch.isnan(x_t).any():
            if t_prev > 0:
                x_t = sqrt_alpha_prev * x_0_pred_detached + sqrt_one_minus_alpha_prev * eps
            else:
                x_t = x_0_pred_detached

    # Convert to [0, 1] and return posterior mean
    x_out = (x_t.squeeze(1) + 1) / 2  # (n_samples, H, W)
    x_out = x_out.clamp(0, 1)

    # Return mean over samples (posterior mean)
    return x_out.mean(dim=0)


# =============================================================================
# 7. DPS-MCG (Manifold Constrained Gradient)
# =============================================================================

def _final_cg_projection(x, y, H, image_size, num_iters=20, lambda_reg=0.01):
    """Final CG projection to improve measurement consistency."""
    device = x.device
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


def dps_mcg_reconstruction(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    guidance_scale: float = 1.0,
    num_steps: Optional[int] = 1000,
    grad_clip: float = 1.0,
    guidance_schedule: str = 'linear_decay',
    final_projection: bool = False,
    cg_iters: int = 20,
    cg_lambda: float = 0.01,
    show_progress: bool = True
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
        diffusion_model: Trained DiffusionModelPCam
        image_size: Image dimension
        sigma_y: Measurement noise level (unused, kept for API compatibility)
        guidance_scale: Base guidance strength (default: 1.0)
        num_steps: Number of diffusion steps (default: 1000)
        grad_clip: Gradient clipping threshold (default: 1.0)
        guidance_schedule: 'constant' or 'linear_decay' (default: 'linear_decay')
        final_projection: Apply final CG projection for measurement consistency
        cg_iters: CG iterations for final projection
        cg_lambda: Regularization for final projection
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    model = diffusion_model

    # Clamp num_steps to valid range
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize from noise
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    # Create timestep schedule (linearly spaced)
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

    n_total_steps = len(timesteps)

    if show_progress:
        timesteps_iter = tqdm(timesteps, desc="DPS-MCG sampling")
    else:
        timesteps_iter = timesteps

    for i, t in enumerate(timesteps_iter):
        t_tensor = torch.tensor([t], device=device)

        # Determine t_prev
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Compute adaptive guidance scale
        progress = i / max(n_total_steps - 1, 1)
        if guidance_schedule == 'linear_decay':
            # Strong guidance early (structure), weak late (details)
            current_guidance = guidance_scale * (1.0 - 0.8 * progress)
        else:
            current_guidance = guidance_scale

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

        # DDIM: re-noise corrected x_0 to x_{t-1}
        if t_prev > 0:
            sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
            sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

            # DDIM deterministic step using corrected x_0
            x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * eps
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
        x_out = _final_cg_projection(x_out, y, H, image_size,
                                      num_iters=cg_iters, lambda_reg=cg_lambda)

    return x_out


# =============================================================================
# 8. DDS (Denoising Diffusion Sampling / DDNM-style)
# =============================================================================

def dds_reconstruction(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    num_steps: Optional[int] = None,
    cg_iters: int = 20,
    n_samples: int = 10,
    show_progress: bool = True
) -> torch.Tensor:
    """
    DDS/DDNM-style reconstruction with range-null space decomposition.

    At each step:
    1. Project x_0 estimate onto measurement-consistent subspace
    2. Use diffusion model for null-space component

    Uses CG for projection instead of explicit pseudoinverse.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained DiffusionModelPCam
        image_size: Image dimension
        sigma_y: Measurement noise level
        num_steps: Number of diffusion steps
        cg_iters: CG iterations for projection
        n_samples: Number of posterior samples (default: 10)
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image (posterior mean)
    """
    device = y.device
    model = diffusion_model
    n = image_size * image_size
    m = H.shape[0]

    if num_steps is None:
        num_steps = model.num_timesteps

    # Clamp num_steps to valid range
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Check if H has orthonormal rows (H @ H.T ≈ I)
    # If so, we can use direct projection instead of CG
    HHT_sample = H[:min(5, m), :] @ H[:min(5, m), :].T
    is_row_orthonormal = torch.allclose(HHT_sample, torch.eye(min(5, m), device=device), atol=1e-5)

    def project_to_measurement(x_flat, y_target):
        """Project x to satisfy Hx = y."""
        residual = y_target - H @ x_flat

        if is_row_orthonormal:
            # Direct projection: x + H.T @ (y - H @ x)
            return x_flat + H.T @ residual
        else:
            # CG to solve H H^T z = residual, then x_corrected = x + H^T z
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

    # Initialize n_samples from noise
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device)

    # Step size for subsampled diffusion (ensure at least 1)
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    # Ensure t=0 is included so we get a clean output without added noise
    if timesteps[-1] != 0:
        timesteps.append(0)

    if show_progress:
        timesteps = tqdm(timesteps, desc=f"DDS sampling (n={n_samples})")

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        # Predict noise for all samples
        with torch.no_grad():
            t_batch = t_tensor.float().expand(n_samples)
            eps = model.model(x_t, t_batch)

        # Estimate x_0
        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] (n_samples, H, W)
        x_0_img = (x_0_pred.squeeze(1) + 1) / 2

        # Project each sample onto measurement-consistent subspace
        x_0_corrected = torch.zeros_like(x_0_img)
        for s in range(n_samples):
            x_0_flat = x_0_img[s].flatten()
            x_0_corrected[s] = project_to_measurement(x_0_flat, y).reshape(image_size, image_size)

        # Back to [-1, 1]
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

    # Convert to [0, 1] and return posterior mean
    x_out = (x_t.squeeze(1) + 1) / 2  # (n_samples, H, W)
    x_out = x_out.clamp(0, 1)

    # Return mean over samples (posterior mean)
    return x_out.mean(dim=0)


# =============================================================================
# Utility: Compute metrics
# =============================================================================

# Global LPIPS model (lazy loaded to avoid overhead if not used)
_lpips_model = None

def _get_lpips_model(device='cpu'):
    """Get or create global LPIPS model."""
    global _lpips_model
    if _lpips_model is None:
        try:
            import lpips
            _lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device)
            _lpips_model.eval()
        except ImportError:
            return None
    return _lpips_model


# =============================================================================
# 9. DPM-Solver Sampler
# =============================================================================

def get_dpm_solver_timesteps(num_steps: int, num_timesteps: int = 1000) -> np.ndarray:
    """
    Get DPM-Solver timesteps with logarithmic spacing.

    DPM-Solver works best with logarithmic spacing in the noise schedule,
    which concentrates steps at low noise levels where details are refined.

    Args:
        num_steps: Number of sampling steps
        num_timesteps: Total diffusion timesteps (typically 1000)

    Returns:
        Array of timesteps in decreasing order
    """
    # Use uniform-logSNR spacing (standard for DPM-Solver)
    # This gives approximately logarithmic spacing in t
    t_start = num_timesteps - 1
    t_end = 0

    # Linear spacing in continuous time, then round to discrete
    timesteps = np.linspace(t_start, t_end, num_steps + 1)
    timesteps = np.round(timesteps).astype(int)

    # Remove duplicates while preserving order
    seen = set()
    unique_timesteps = []
    for t in timesteps:
        if t not in seen:
            seen.add(t)
            unique_timesteps.append(t)

    return np.array(unique_timesteps)


def dpm_solver_step(
    x_t: torch.Tensor,
    t: int,
    t_prev: int,
    model,
    order: int = 2,
    prev_eps: list = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single step of DPM-Solver (order 1 or 2).

    DPM-Solver uses the exponential integrator formulation of the
    probability flow ODE for faster convergence.

    Args:
        x_t: Current noisy sample
        t: Current timestep
        t_prev: Previous (smaller) timestep
        model: Diffusion model with noise prediction
        order: Solver order (1 or 2)
        prev_eps: List of previous noise predictions (for order > 1)

    Returns:
        Tuple of (x_{t_prev}, current_eps)
    """
    device = x_t.device
    t_tensor = torch.tensor([t], device=device)

    # Get noise schedule values
    alpha_t = model.sqrt_alphas_cumprod[t]
    sigma_t = model.sqrt_one_minus_alphas_cumprod[t]
    alpha_prev = model.sqrt_alphas_cumprod[t_prev]
    sigma_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

    # Predict noise
    eps = model.model(x_t, t_tensor.float())

    # Compute lambda (log-SNR) values
    # lambda = log(alpha/sigma)
    lambda_t = torch.log(alpha_t / sigma_t)
    lambda_prev = torch.log(alpha_prev / sigma_prev)
    h = lambda_prev - lambda_t  # Step size in lambda space

    if order == 1 or prev_eps is None or len(prev_eps) == 0:
        # First-order (DPM-Solver-1, equivalent to DDIM)
        # x_{t-1} = (alpha_{t-1}/alpha_t) * x_t - sigma_{t-1} * (e^h - 1) * eps
        x_prev = (alpha_prev / alpha_t) * x_t - sigma_prev * (torch.exp(h) - 1) * eps
    else:
        # Second-order (DPM-Solver-2)
        eps_prev = prev_eps[-1]

        # Linear extrapolation for better noise estimate
        # This uses the derivative of eps w.r.t. lambda
        r = h / (lambda_t - torch.log(model.sqrt_alphas_cumprod[t + 1] /
                                       model.sqrt_one_minus_alphas_cumprod[t + 1] + 1e-8) + 1e-8)
        r = torch.clamp(r, 0.0, 2.0)  # Stability

        # Second-order update
        D = (1 + 0.5 / r) * eps - (0.5 / r) * eps_prev
        x_prev = (alpha_prev / alpha_t) * x_t - sigma_prev * (torch.exp(h) - 1) * D

    return x_prev, eps


# =============================================================================
# 10. DPS with DPM-Solver
# =============================================================================

def dps_reconstruction_dpm(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    guidance_scale: float = 1.0,
    num_steps: int = 50,
    solver_order: int = 2,
    show_progress: bool = True
) -> torch.Tensor:
    """
    DPS reconstruction using DPM-Solver sampler.

    Uses DPM-Solver for faster sampling (10-50 steps) while applying
    DPS guidance at each step for measurement consistency.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained DiffusionModelPCam
        image_size: Image dimension
        sigma_y: Measurement noise level
        guidance_scale: Guidance strength (typical: 0.1 - 1.0)
        num_steps: Number of DPM-Solver steps (default: 50)
        solver_order: DPM-Solver order (1 or 2)
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    model = diffusion_model

    # Get DPM-Solver timesteps
    timesteps = get_dpm_solver_timesteps(num_steps, model.num_timesteps)

    # Initialize from noise
    x_t = torch.randn(1, 1, image_size, image_size, device=device)

    # Track previous noise predictions for higher-order solver
    prev_eps = []

    iterator = range(len(timesteps) - 1)
    if show_progress:
        iterator = tqdm(iterator, desc="DPS-DPM sampling")

    for i in iterator:
        t = timesteps[i]
        t_prev = timesteps[i + 1]
        t_tensor = torch.tensor([t], device=device)

        # Enable gradients for guidance
        x_t = x_t.detach().requires_grad_(True)

        with torch.enable_grad():
            # Predict noise
            eps = model.model(x_t, t_tensor.float())

            # Estimate x_0 using Tweedie's formula
            alpha_t = model.sqrt_alphas_cumprod[t]
            sigma_t = model.sqrt_one_minus_alphas_cumprod[t]
            x_0_pred = (x_t - sigma_t * eps) / alpha_t

            # Convert to [0, 1] for measurement
            x_0_img = (x_0_pred + 1) / 2
            x_0_flat = x_0_img.squeeze().flatten()

            # Measurement residual
            residual = y - H @ x_0_flat
            residual_norm = torch.sqrt((residual ** 2).sum() + 1e-8)

            # DPS loss
            loss = 0.5 * (residual ** 2).sum()

            # Compute gradient
            grad = torch.autograd.grad(loss, x_t)[0]

        # DPM-Solver step (without guidance first)
        x_t_detached = x_t.detach()

        # Get noise schedule values
        alpha_prev = model.sqrt_alphas_cumprod[t_prev]
        sigma_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

        # Compute step
        lambda_t = torch.log(alpha_t / sigma_t)
        lambda_prev = torch.log(alpha_prev / sigma_prev)
        h = lambda_prev - lambda_t

        if solver_order == 1 or len(prev_eps) == 0:
            # First-order update
            x_prev = (alpha_prev / alpha_t) * x_t_detached - sigma_prev * (torch.exp(h) - 1) * eps.detach()
        else:
            # Second-order update
            eps_prev = prev_eps[-1]
            # Approximate r for stability
            r = 0.5  # Fixed ratio for stability
            D = (1 + 0.5 / r) * eps.detach() - (0.5 / r) * eps_prev
            x_prev = (alpha_prev / alpha_t) * x_t_detached - sigma_prev * (torch.exp(h) - 1) * D

        # Apply DPS guidance
        guidance_step = (guidance_scale / residual_norm.detach()) * grad.detach()
        x_t = x_prev - guidance_step

        # Update previous eps for higher-order solver
        prev_eps.append(eps.detach())
        if len(prev_eps) > 1:
            prev_eps = prev_eps[-1:]  # Keep only last one

    # Convert to [0, 1]
    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    return x_out


# =============================================================================
# 11. DDS with DPM-Solver
# =============================================================================

def dds_reconstruction_dpm(
    y: torch.Tensor,
    H: torch.Tensor,
    diffusion_model,
    image_size: int = 128,
    sigma_y: float = 0.01,
    num_steps: int = 50,
    solver_order: int = 2,
    cg_iters: int = 20,
    show_progress: bool = True
) -> torch.Tensor:
    """
    DDS/DDNM-style reconstruction with DPM-Solver sampler.

    Uses DPM-Solver for the diffusion sampling while applying
    range-null space decomposition for measurement consistency.

    Args:
        y: (m,) measurements
        H: (m, n) measurement matrix
        diffusion_model: Trained DiffusionModelPCam
        image_size: Image dimension
        sigma_y: Measurement noise level
        num_steps: Number of DPM-Solver steps (default: 50)
        solver_order: DPM-Solver order (1 or 2)
        cg_iters: CG iterations for projection
        show_progress: Show progress bar

    Returns:
        (image_size, image_size) reconstructed image
    """
    device = y.device
    model = diffusion_model
    n = image_size * image_size
    m = H.shape[0]

    # Get DPM-Solver timesteps
    timesteps = get_dpm_solver_timesteps(num_steps, model.num_timesteps)

    # CG projection function
    def project_to_measurement(x_flat, y_target):
        """Project x to satisfy Hx = y using CG."""
        residual = y_target - H @ x_flat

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

    # Track previous noise predictions for higher-order solver
    prev_eps = []

    iterator = range(len(timesteps) - 1)
    if show_progress:
        iterator = tqdm(iterator, desc="DDS-DPM sampling")

    for i in iterator:
        t = timesteps[i]
        t_prev = timesteps[i + 1]
        t_tensor = torch.tensor([t], device=device)

        # Predict noise
        with torch.no_grad():
            eps = model.model(x_t, t_tensor.float())

        # Estimate x_0
        alpha_t = model.sqrt_alphas_cumprod[t]
        sigma_t = model.sqrt_one_minus_alphas_cumprod[t]
        x_0_pred = (x_t - sigma_t * eps) / alpha_t
        x_0_pred = x_0_pred.clamp(-1, 1)

        # Convert to [0, 1] and flatten
        x_0_img = (x_0_pred + 1) / 2
        x_0_flat = x_0_img.squeeze().flatten()

        # Project onto measurement-consistent subspace
        x_0_corrected = project_to_measurement(x_0_flat, y)

        # Back to image space and [-1, 1]
        x_0_corrected = x_0_corrected.reshape(image_size, image_size)
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected_norm = x_0_corrected * 2 - 1
        x_0_corrected_4d = x_0_corrected_norm.unsqueeze(0).unsqueeze(0)

        # DPM-Solver step from corrected x_0
        alpha_prev = model.sqrt_alphas_cumprod[t_prev]
        sigma_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

        # Re-noise to t_prev level
        if t_prev > 0:
            noise = torch.randn_like(x_t)
            x_t = alpha_prev * x_0_corrected_4d + sigma_prev * noise
        else:
            x_t = x_0_corrected_4d

        prev_eps.append(eps)
        if len(prev_eps) > 1:
            prev_eps = prev_eps[-1:]

    # Convert to [0, 1]
    x_out = (x_t.squeeze() + 1) / 2
    x_out = x_out.clamp(0, 1)

    return x_out


def compute_metrics(
    reconstruction: torch.Tensor,
    ground_truth: torch.Tensor,
    compute_lpips: bool = True
) -> dict:
    """
    Compute reconstruction quality metrics.

    Args:
        reconstruction: (H, W) reconstructed image
        ground_truth: (H, W) ground truth image
        compute_lpips: Whether to compute LPIPS (slower but perceptual)

    Returns:
        Dictionary with PSNR, SSIM, MSE, LPIPS
    """
    recon = reconstruction.detach().cpu()
    gt = ground_truth.detach().cpu()

    recon_np = recon.numpy()
    gt_np = gt.numpy()

    # MSE
    mse = np.mean((recon_np - gt_np) ** 2)

    # PSNR
    if mse > 0:
        psnr = 10 * np.log10(1.0 / mse)
    else:
        psnr = float('inf')

    # SSIM
    try:
        from skimage.metrics import structural_similarity as ssim
        ssim_val = ssim(recon_np, gt_np, data_range=1.0)
    except ImportError:
        ssim_val = None

    # LPIPS (perceptual similarity - lower is better)
    lpips_val = None
    if compute_lpips:
        lpips_model = _get_lpips_model(device='cpu')
        if lpips_model is not None:
            # LPIPS expects (N, C, H, W) in [-1, 1] range
            # For grayscale, repeat to 3 channels
            recon_lpips = recon.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
            gt_lpips = gt.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
            # Convert [0,1] to [-1,1]
            recon_lpips = recon_lpips * 2 - 1
            gt_lpips = gt_lpips * 2 - 1
            with torch.no_grad():
                lpips_val = lpips_model(recon_lpips, gt_lpips).item()

    return {
        'mse': float(mse),
        'psnr': float(psnr),
        'ssim': float(ssim_val) if ssim_val is not None else None,
        'lpips': float(lpips_val) if lpips_val is not None else None
    }
