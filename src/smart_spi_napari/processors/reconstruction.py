#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :   reconstruction.py
@Author  :   Marcos Obando
@Desc    :   Reconstruction methods for single-pixel measurements.

A single-pixel acquisition gives ``y = M x``, where each row of ``M`` is one
projected pattern and ``x`` is the (flattened) object. Recovering ``x`` is what
this module does, with a few interchangeable methods behind one entry point,
:func:`reconstruct`.

Scaling
-------
All methods estimate the *same* quantity on the *same* scale, so switching
method in the GUI changes the image, not its brightness. This is done by
normalising the operator: with ``L`` the largest eigenvalue of ``M.T @ M``,

    A = M / sqrt(L)        y_t = y * sqrt(L)

so ``A.T @ A`` has unit spectral norm and ``A.T @ y_t == M.T @ y``, the
backprojection. For an orthogonal design (Hadamard, where ``M.T @ M == L I``)
the least-squares solution of the normalised problem *is* the backprojection,
so every method is a refinement of the same estimate and the regularisation
parameters are relative to the image scale rather than to the detector volts.

Deep Learning Methods
---------------------
DPIR, DPS, and DDS require pretrained neural network weights:
- DPIR: DRUNet denoiser weights (from DPIR paper)
- DPS/DDS: Diffusion model weights trained on target domain

Set the following environment variables to specify model paths:
- SMARTSPI_DRUNET_PATH: Path to DRUNet weights (.pth)
- SMARTSPI_DIFFUSION_PATH: Path to diffusion model weights (.pth)
'''

import os
import numpy as np

__all__ = [
    "available_methods",
    "reconstruct",
    "backprojection",
    "ridge",
    "tv",
    "dpir",
    "dps",
    "dds",
]

# Lazy-loaded model caches
_drunet_model = None
_diffusion_model = None


def available_methods():
    """Method names accepted by :func:`reconstruct`, in menu order."""
    return list(_METHODS)


def _as_operator(matrix):
    """(A-apply, A.T-apply, sqrt(L)) for the normalised operator."""
    matrix = np.asarray(matrix, dtype=float)
    scale = np.sqrt(_spectral_norm(matrix))
    if scale == 0:
        scale = 1.0
    return (
        lambda x: (matrix @ x) / scale,
        lambda v: (matrix.T @ v) / scale,
        scale,
    )


def _spectral_norm(matrix, iterations=30, seed=0):
    """
    Largest eigenvalue of ``M.T @ M`` by power iteration.

    Never forms ``M.T @ M`` -- at order 128 that would be a 16384x16384 matrix.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=matrix.shape[1])
    norm = np.linalg.norm(v)
    if norm == 0:
        return 1.0
    v /= norm

    value = 1.0
    for _ in range(iterations):
        v = matrix.T @ (matrix @ v)
        value = np.linalg.norm(v)
        if value == 0:
            return 1.0
        v /= value
    return float(value)


def backprojection(matrix, measurement, shape, **_):
    """
    Adjoint (matched filter) estimate, ``M.T @ y``.

    Exact for an orthogonal pattern set and noise-free data, which is why it is
    the default. It applies no regularisation, so it passes measurement noise
    straight through.
    """
    return (np.asarray(matrix, dtype=float).T @ measurement).reshape(shape)


def ridge(matrix, measurement, shape, alpha=1e-2, tol=1e-8, maxiter=None, **_):
    """
    Tikhonov-regularised least squares.

    Solves ``min_x ||A x - y||^2 + alpha ||x||^2`` via conjugate gradients on
    the normal equations ``(A.T A + alpha I) x = A.T y``. CG only ever needs
    matrix-vector products, so nothing of size n_pixels^2 is allocated.

    ``alpha`` is relative to the image scale: on an orthogonal design the
    result is simply the backprojection shrunk by ``1 / (1 + alpha)``, so small
    values (1e-3 .. 1e-1) trade a little contrast for noise suppression.
    """
    from scipy.sparse.linalg import LinearOperator

    forward, adjoint, scale = _as_operator(matrix)
    rhs = adjoint(np.asarray(measurement, dtype=float) * scale)
    n = rhs.size

    operator = LinearOperator(
        (n, n),
        matvec=lambda x: adjoint(forward(x)) + alpha * x,
        dtype=float,
    )
    solution, _info = _cg(operator, rhs, tol=tol, maxiter=maxiter)
    return solution.reshape(shape)


def tv(
    matrix,
    measurement,
    shape,
    weight=0.02,
    iterations=60,
    tv_iterations=100,
    **_,
):
    """
    Total-variation regularised reconstruction.

    Solves ``min_x ||A x - y||^2 / 2 + weight * TV(x)`` with FISTA: a gradient
    step on the data term followed by the TV proximal operator (Chambolle's
    denoiser). Because ``A`` is normalised its Lipschitz constant is 1, so the
    step size is 1 and ``weight`` maps directly onto the denoiser strength.

    Edge preserving, so it suppresses noise far better than ridge on piecewise
    smooth objects, at the cost of flattening low-contrast texture.
    """
    from skimage.restoration import denoise_tv_chambolle

    forward, adjoint, scale = _as_operator(matrix)
    target = np.asarray(measurement, dtype=float) * scale

    x = adjoint(target)          # start from the backprojection
    z = x.copy()
    t = 1.0

    for _ in range(int(iterations)):
        gradient = adjoint(forward(z) - target)
        candidate = (z - gradient).reshape(shape)
        x_next = denoise_tv_chambolle(
            candidate, weight=weight, max_num_iter=int(tv_iterations)
        ).reshape(-1)

        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next

    return x.reshape(shape)


def dpir(
    matrix,
    measurement,
    shape,
    num_iters=100,
    lambda_reg=1.0,
    sigma_schedule='linear',
    cg_iters=50,
    **_,
):
    """
    Deep Plug-and-Play Image Restoration.

    Alternates between:
    1. Proximal data step via CG (memory efficient)
    2. Denoising step: z_k = D_sigma(x_k) using DRUNet

    Parameters
    ----------
    matrix : (n_patterns, n_pixels) array
        Measurement matrix.
    measurement : (n_patterns,) array
        Detector measurements.
    shape : tuple
        Output image shape.
    num_iters : int
        Number of HQS iterations.
    lambda_reg : float
        Regularization parameter.
    sigma_schedule : str
        'linear' or 'exponential' noise schedule.
    cg_iters : int
        Conjugate gradient iterations per step.
    """
    global _drunet_model

    try:
        import torch
    except ImportError:
        raise ImportError("DPIR requires PyTorch. Install with: pip install torch")

    from .drunet import UNetRes

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load DRUNet model if not already loaded
    if _drunet_model is None:
        drunet_path = os.environ.get('SMARTSPI_DRUNET_PATH')
        if drunet_path is None or not os.path.exists(drunet_path):
            raise FileNotFoundError(
                "DPIR requires DRUNet weights. Set SMARTSPI_DRUNET_PATH "
                "environment variable to the path of drunet_gray.pth"
            )

        _drunet_model = UNetRes(
            in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4,
            act_mode='R', downsample_mode='strideconv', upsample_mode='convtranspose'
        )
        state_dict = torch.load(drunet_path, map_location=device, weights_only=True)
        _drunet_model.load_state_dict(state_dict, strict=True)
        _drunet_model = _drunet_model.to(device)
        _drunet_model.eval()
        print(f"Loaded DRUNet weights from {drunet_path}")

    # Convert to torch tensors
    H = torch.tensor(matrix, dtype=torch.float32, device=device)
    y = torch.tensor(measurement, dtype=torch.float32, device=device)
    n = shape[0] * shape[1]

    # Initialize with backprojection
    forward, adjoint, scale = _as_operator(matrix)
    z = torch.tensor(
        backprojection(matrix, measurement, shape).flatten(),
        dtype=torch.float32, device=device
    )

    # CG solver for (H^T H + lambda I) x = b
    def cg_solve(b, x0, num_iter):
        def matvec(x):
            return H.T @ (H @ x) + lambda_reg * x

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

    for i in range(num_iters):
        sigma = sigmas[i]

        # Data step: solve (H^T H + lambda I) x = H^T y + lambda z
        rhs = Hty + lambda_reg * z
        x = cg_solve(rhs, z, cg_iters)

        # Denoising step
        x_img = x.reshape(1, 1, shape[0], shape[1])
        noise_map = torch.full_like(x_img, sigma)
        x_input = torch.cat([x_img, noise_map], dim=1)

        with torch.no_grad():
            z_img = _drunet_model(x_input)

        z = z_img.flatten()
        z = z.clamp(0, 1)

    return z.cpu().numpy().reshape(shape)


def dps(
    matrix,
    measurement,
    shape,
    guidance_scale=1.0,
    num_steps=100,
    n_samples=4,
    grad_clip=1.0,
    **_,
):
    """
    Diffusion Posterior Sampling.

    Guides a pretrained diffusion prior with the measurement likelihood
    gradient at each reverse-diffusion step.

    Parameters
    ----------
    matrix : (n_patterns, n_pixels) array
        Measurement matrix.
    measurement : (n_patterns,) array
        Detector measurements.
    shape : tuple
        Output image shape.
    guidance_scale : float
        Guidance strength (typical: 0.1 - 1.0).
    num_steps : int
        Number of diffusion steps.
    n_samples : int
        Number of posterior samples to average.
    grad_clip : float
        Gradient clipping threshold.
    """
    global _diffusion_model

    try:
        import torch
    except ImportError:
        raise ImportError("DPS requires PyTorch. Install with: pip install torch")

    from .diffusion import DiffusionModel

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image_size = shape[0]

    # Load diffusion model if not already loaded
    if _diffusion_model is None or _diffusion_model.image_size != image_size:
        diffusion_path = os.environ.get('SMARTSPI_DIFFUSION_PATH')
        if diffusion_path is None or not os.path.exists(diffusion_path):
            raise FileNotFoundError(
                "DPS requires diffusion model weights. Set SMARTSPI_DIFFUSION_PATH "
                "environment variable to the path of your diffusion model .pth file"
            )
        _diffusion_model = DiffusionModel.from_checkpoint(diffusion_path, device=device)
        _diffusion_model.eval()
        print(f"Loaded diffusion model from {diffusion_path}")

    model = _diffusion_model

    # Convert to torch tensors
    H = torch.tensor(matrix, dtype=torch.float32, device=device)
    y = torch.tensor(measurement, dtype=torch.float32, device=device)

    # Clamp num_steps to valid range
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize n_samples from noise
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device, dtype=torch.float32)

    # Create timestep schedule
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

    n_total_steps = len(timesteps)

    for i, t in enumerate(timesteps):
        t_tensor = torch.tensor([t], device=device)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

        # Enable gradients for guidance
        x_t = x_t.detach().requires_grad_(True)

        # Predict noise for all samples
        t_batch = t_tensor.float().expand(n_samples)
        eps = model.model(x_t, t_batch)

        sqrt_alpha_t = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = model.sqrt_one_minus_alphas_cumprod[t]

        # Noise-level scaling from DPS paper
        progress = i / max(n_total_steps - 1, 1)
        current_guidance = guidance_scale * sqrt_one_minus_alpha_t.item()

        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # Convert to [0, 1] for measurement
        x_0_01 = (x_0_pred.squeeze(1) + 1) / 2

        # Compute measurement loss
        total_loss = 0
        for s in range(n_samples):
            x_0_flat = x_0_01[s].flatten()
            residual = y - H @ x_0_flat
            total_loss = total_loss + 0.5 * (residual ** 2).sum()

        # Compute gradient w.r.t. x_t
        grad = torch.autograd.grad(total_loss, x_t)[0]

        # Detach for sampling step
        x_t = x_t.detach()
        eps = eps.detach()

        # Gradient clipping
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
    x_out = (x_t.squeeze(1) + 1) / 2
    x_out = x_out.clamp(0, 1)
    x_out = x_out.mean(dim=0)

    return x_out.cpu().numpy().reshape(shape)


def dds(
    matrix,
    measurement,
    shape,
    num_steps=100,
    n_samples=4,
    cg_iters=20,
    **_,
):
    """
    Decomposed Diffusion Sampling (DDNM-style).

    At each step:
    1. Project x_0 estimate onto measurement-consistent subspace
    2. Use diffusion model for null-space component

    Parameters
    ----------
    matrix : (n_patterns, n_pixels) array
        Measurement matrix.
    measurement : (n_patterns,) array
        Detector measurements.
    shape : tuple
        Output image shape.
    num_steps : int
        Number of diffusion steps.
    n_samples : int
        Number of posterior samples to average.
    cg_iters : int
        CG iterations for projection.
    """
    global _diffusion_model

    try:
        import torch
    except ImportError:
        raise ImportError("DDS requires PyTorch. Install with: pip install torch")

    from .diffusion import DiffusionModel

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image_size = shape[0]
    m = matrix.shape[0]

    # Load diffusion model if not already loaded
    if _diffusion_model is None or _diffusion_model.image_size != image_size:
        diffusion_path = os.environ.get('SMARTSPI_DIFFUSION_PATH')
        if diffusion_path is None or not os.path.exists(diffusion_path):
            raise FileNotFoundError(
                "DDS requires diffusion model weights. Set SMARTSPI_DIFFUSION_PATH "
                "environment variable to the path of your diffusion model .pth file"
            )
        _diffusion_model = DiffusionModel.from_checkpoint(diffusion_path, device=device)
        _diffusion_model.eval()
        print(f"Loaded diffusion model from {diffusion_path}")

    model = _diffusion_model

    # Convert to torch tensors
    H = torch.tensor(matrix, dtype=torch.float32, device=device)
    y = torch.tensor(measurement, dtype=torch.float32, device=device)

    # Check if H has orthonormal rows
    HHT_sample = H[:min(5, m), :] @ H[:min(5, m), :].T
    is_row_orthonormal = torch.allclose(
        HHT_sample, torch.eye(min(5, m), device=device), atol=1e-5
    )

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

    # Clamp num_steps
    num_steps = min(num_steps, model.num_timesteps)
    num_steps = max(num_steps, 1)

    # Initialize n_samples from noise
    x_t = torch.randn(n_samples, 1, image_size, image_size, device=device)

    # Step size for subsampled diffusion
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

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

        # Convert to [0, 1]
        x_0_img = (x_0_pred.squeeze(1) + 1) / 2

        # Project each sample onto measurement-consistent subspace
        x_0_corrected = torch.zeros_like(x_0_img)
        for s in range(n_samples):
            x_0_flat = x_0_img[s].flatten()
            x_0_corrected[s] = project_to_measurement(x_0_flat, y).reshape(image_size, image_size)

        # Back to [-1, 1]
        x_0_corrected = x_0_corrected.clamp(0, 1)
        x_0_corrected = x_0_corrected * 2 - 1
        x_0_corrected = x_0_corrected.unsqueeze(1)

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
    x_out = (x_t.squeeze(1) + 1) / 2
    x_out = x_out.clamp(0, 1)
    x_out = x_out.mean(dim=0)

    return x_out.cpu().numpy().reshape(shape)


#: Menu order matches Reconstruction_modes in the acquisition widget.
_METHODS = {
    "backprojection": backprojection,
    "ridge": ridge,
    "tv": tv,
    "dpir": dpir,
    "dps": dps,
    "dds": dds,
}


def reconstruct(matrix, measurement, shape, method="backprojection", **params):
    """
    Reconstruct an image from single-pixel measurements.

    Parameters
    ----------
    matrix : (n_patterns, n_pixels) array
        Measurement matrix; row k is pattern k.
    measurement : (n_patterns,) array
        One detector value per projected pattern.
    shape : tuple
        Output image shape.
    method : str
        One of :func:`available_methods`.
    **params
        Passed to the method; unknown keys are ignored, so the GUI can hand
        over every parameter it holds regardless of the method selected.
    """
    key = str(method).strip().lower()
    if key not in _METHODS:
        raise ValueError(
            f"Unknown reconstruction method '{method}'. "
            f"Available: {', '.join(available_methods())}"
        )

    measurement = np.asarray(measurement, dtype=float).reshape(-1)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] != measurement.size:
        raise ValueError(
            f"Measurement has {measurement.size} points but the pattern matrix "
            f"has {matrix.shape[0]} rows."
        )

    return _METHODS[key](matrix, measurement, shape, **params)


def _cg(operator, rhs, tol, maxiter):
    """conjugate gradients, across the scipy 1.12 tol -> rtol rename."""
    from scipy.sparse.linalg import cg

    try:
        return cg(operator, rhs, rtol=tol, maxiter=maxiter)
    except TypeError:  # pragma: no cover - scipy < 1.12
        return cg(operator, rhs, tol=tol, maxiter=maxiter)
