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

so ``A.T @ A`` has unit spectral norm. The reference estimate is the
pseudo-inverse of the normalised problem, ``pinv(A) @ y_t == L * pinv(M) @ y``
(see :func:`backprojection`). For an orthogonal design (Hadamard, where
``M.T @ M == L I``) it equals the plain backprojection ``M.T @ y``; for any
other pattern set (random, undersampled, ...) the transpose is not the
inverse, and the pseudo-inverse is what removes the pattern correlations.
Every method is a regularised refinement of that same estimate -- ridge with
``alpha -> 0`` *is* it -- and the regularisation parameters are relative to
the image scale rather than to the detector volts.

Deep Learning Methods
---------------------
DPIR, DPS, and DDS require pretrained neural network weights:
- DPIR: DRUNet denoiser weights (from DPIR paper)
- DPS/DDS: Diffusion model weights trained on target domain

The weights bundled in ``smart_spi_napari/weights`` are used by default;
environment variables override them:
- SMARTSPI_DRUNET_PATH: Path to DRUNet weights (.pth)
- SMARTSPI_DIFFUSION_PATH: Path to diffusion model weights (.pth)

DPS/DDS take a ``prior`` ('auto', 'mnist' at 32x32, 'pcam' at 128x128). The
diffusion runs at the prior's own resolution; its Tweedie estimate x0 is
resampled to the reconstruction grid wherever the measurement enters.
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
_diffusion_models = {}  # checkpoint path -> DiffusionModel

_WEIGHTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights'
)

#: Bundled diffusion priors: name -> (checkpoint file, training resolution).
DIFFUSION_PRIORS = {
    'mnist': ('mnist_diffusion_size32_steps200.pt', 32),
    'pcam': ('pcam_diffusion_128.pt', 128),
}


def _diffusion_path(prior, shape, method):
    """SMARTSPI_DIFFUSION_PATH if set, else the bundled checkpoint for ``prior``."""
    path = os.environ.get('SMARTSPI_DIFFUSION_PATH')
    if not path:
        key = str(prior).strip().lower()
        if key == 'auto':
            # Closest training resolution; ties go to the larger model, so the
            # Tweedie estimate is downsampled rather than upsampled.
            size = max(shape)
            key = min(
                DIFFUSION_PRIORS,
                key=lambda k: (abs(np.log(DIFFUSION_PRIORS[k][1] / size)),
                               -DIFFUSION_PRIORS[k][1]),
            )
        if key not in DIFFUSION_PRIORS:
            raise ValueError(
                f"Unknown diffusion prior '{prior}'. "
                f"Available: auto, {', '.join(DIFFUSION_PRIORS)}"
            )
        path = os.path.join(_WEIGHTS_DIR, DIFFUSION_PRIORS[key][0])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{method} requires diffusion model weights; not found at {path}. "
            "Download it from https://zenodo.org/records/25186176 into that folder, or set "
            "SMARTSPI_DIFFUSION_PATH to your diffusion model checkpoint."
        )
    return path


def _load_diffusion(prior, shape, method, device):
    """Cached diffusion model for ``prior``; architecture read off the checkpoint."""
    import torch

    from .diffusion_mnist import MNISTDiffusion, is_mnist_state_dict
    from .diffusion_pcam import DiffusionModel

    path = _diffusion_path(prior, shape, method)
    model = _diffusion_models.get(path)
    if model is None:
        # mmap: peek at the layer names without reading a large file twice
        try:
            checkpoint = torch.load(path, map_location='cpu', mmap=True,
                                    weights_only=False)
        except (RuntimeError, TypeError):  # legacy format, or torch < 2.1
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint.get('model_state_dict') or \
            checkpoint.get('ema_state_dict', {}).get('shadow', {})
        if is_mnist_state_dict(state):
            model = MNISTDiffusion.from_checkpoint(checkpoint, device=device)
        else:
            del checkpoint
            model = DiffusionModel.from_checkpoint(path, device=device)
        model.eval()
        _diffusion_models[path] = model
        print(f"Loaded diffusion model ({model.image_size}x{model.image_size}) "
              f"from {path}")
    return model


def _resample(x, size):
    """Resize a (n, 1, h, w) batch to ``size``; identity if already there.

    Bilinear with antialiasing, so downsampling averages instead of aliasing.
    Differentiable, so DPS gradients flow back through it.
    """
    import torch.nn.functional as F

    size = tuple(int(v) for v in size)
    if tuple(x.shape[-2:]) == size:
        return x
    return F.interpolate(
        x, size=size, mode='bilinear', align_corners=False, antialias=True
    )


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


def _pinv_solve(matrix, measurement, tol=1e-12, maxiter=None):
    """
    Minimum-norm least-squares solution of the normalised problem, flattened.

    ``pinv(A) @ y_t`` via LSQR: matrix-free, so nothing of size n_pixels^2 is
    built, and started from zero it converges to the minimum-norm solution
    when the pattern set is undersampled. On an orthogonal design (Hadamard)
    it converges in one iteration to ``M.T @ y``.
    """
    from scipy.sparse.linalg import LinearOperator, lsqr

    forward, adjoint, scale = _as_operator(matrix)
    m, n = np.shape(matrix)
    operator = LinearOperator(
        (m, n), matvec=forward, rmatvec=adjoint, dtype=float
    )
    target = np.asarray(measurement, dtype=float).reshape(-1) * scale
    return lsqr(
        operator, target, atol=tol, btol=tol,
        iter_lim=maxiter or 4 * n,
    )[0]


def backprojection(matrix, measurement, shape, **_):
    """
    Pseudo-inverse estimate, ``pinv(A) @ y_t == L * pinv(M) @ y``.

    For an orthogonal pattern set (Hadamard) this is the adjoint ``M.T @ y``;
    for anything else the transpose is not the inverse, and the pseudo-inverse
    undoes the pattern correlations (minimum-norm solution when undersampled).
    Exact for a full-rank design and noise-free data, which is why it is the
    default. It applies no regularisation, so on ill-conditioned pattern sets
    it amplifies noise -- use ridge, TV, DPIR, DPS or DDS there.
    """
    return _pinv_solve(matrix, measurement).reshape(shape)


def ridge(matrix, measurement, shape, alpha=1e-2, tol=1e-8, maxiter=None, **_):
    """
    Tikhonov-regularised least squares.

    Solves ``min_x ||A x - y||^2 + alpha ||x||^2`` via conjugate gradients on
    the normal equations ``(A.T A + alpha I) x = A.T y``. CG only ever needs
    matrix-vector products, so nothing of size n_pixels^2 is allocated.

    ``alpha`` is relative to the image scale: on an orthogonal design the
    result is simply the backprojection shrunk by ``1 / (1 + alpha)``, so small
    values (1e-3 .. 1e-1) trade a little contrast for noise suppression. On
    any design, ``alpha -> 0`` gives the pseudo-inverse (:func:`backprojection`),
    the minimum-norm solution when the pattern set is undersampled.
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

    x = _pinv_solve(matrix, measurement)   # start from the pseudo-inverse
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


def _unit_problem(matrix, measurement, device):
    """
    The measurement problem rewritten for an image ``u`` in [0, 1].

    Learned priors (DRUNet, the diffusion models) expect a fixed intensity
    range, but the detector gives arbitrary units. With the normalised
    operator ``A = M / s`` (unit norm) and ``y_t = y * s``, the image is
    mapped ``x = lo + span * u`` using the pseudo-inverse's range, so

        A u = y_u,   y_u = (y_t - lo * A @ 1) / span.

    Returns ``(A, y_u, lo, span, u0)`` as torch tensors, ``u0`` being the
    pseudo-inverse in [0, 1]. Map results back with ``lo + span * u``.
    """
    import torch

    _, _, scale = _as_operator(matrix)
    A = torch.tensor(np.asarray(matrix, dtype=float) / scale,
                     dtype=torch.float32, device=device)
    y_t = torch.tensor(np.asarray(measurement, dtype=float).reshape(-1) * scale,
                       dtype=torch.float32, device=device)
    # Range from the pseudo-inverse, robust to a few hot pixels
    x_pinv = torch.tensor(_pinv_solve(matrix, measurement),
                          dtype=torch.float32, device=device)
    lo, hi = torch.quantile(x_pinv, 0.005), torch.quantile(x_pinv, 0.995)
    span = (hi - lo).clamp_min(1e-12)
    y_u = (y_t - lo * A.sum(dim=1)) / span
    u0 = (x_pinv - lo) / span
    return A, y_u, lo, span, u0


def dpir(
    matrix,
    measurement,
    shape,
    num_iters=24,
    noise_level=0.02,
    lambda_reg=0.23,
    sigma_max=49 / 255,
    cg_iters=30,
    **_,
):
    """
    Deep Plug-and-Play Image Restoration (Zhang et al., 2021), HQS splitting.

    Alternates
      1. data step: (A.T A + mu_k I) x = A.T y + mu_k z   (CG)
      2. prior step: z = DRUNet(x, sigma_k)
    with sigma_k log-spaced from ``sigma_max`` down to ``noise_level`` and
    mu_k = lambda_reg * noise_level**2 / sigma_k**2, as in the paper.

    The operator is normalised like every other method here (``A.T A`` has
    unit norm), and the image is mapped to [0, 1] for the denoiser using the
    backprojection's range, then mapped back, so the output has the same
    scale as backprojection/ridge/TV.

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
    noise_level : float
        Measurement noise std, relative to the image range [0, 1]. Lower
        trusts the data more; raise it on noisy acquisitions.
    lambda_reg : float
        Prior strength (paper default 0.23).
    sigma_max : float
        Denoiser strength at the first iteration.
    cg_iters : int
        Conjugate gradient iterations per data step.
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
        # Env var overrides; otherwise use the weights bundled with the package
        bundled = os.path.join(_WEIGHTS_DIR, 'drunet_gray.pth')
        drunet_path = os.environ.get('SMARTSPI_DRUNET_PATH') or bundled
        if not os.path.exists(drunet_path):
            raise FileNotFoundError(
                f"DPIR requires DRUNet weights; not found at {drunet_path}. "
                "Download drunet_gray.pth from https://zenodo.org/records/25186176 into that folder, or "
                "set SMARTSPI_DRUNET_PATH to its path."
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

    import torch.nn.functional as F

    A, y_u, lo, span, u0 = _unit_problem(matrix, measurement, device)
    h, w = shape
    Aty = A.T @ y_u

    def cg_solve(b, x0, mu):
        x = x0.clone()
        r = b - (A.T @ (A @ x) + mu * x)
        p = r.clone()
        rsold = (r * r).sum()
        for _ in range(cg_iters):
            Ap = A.T @ (A @ p) + mu * p
            alpha = rsold / ((p * Ap).sum() + 1e-12)
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = (r * r).sum()
            if torch.sqrt(rsnew) < 1e-7:
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        return x

    # DRUNet has 3 downsamplings: pad to a multiple of 8
    ph, pw = (-h) % 8, (-w) % 8

    def denoise(u, sigma):
        img = u.reshape(1, 1, h, w)
        if ph or pw:
            img = F.pad(img, (0, pw, 0, ph), mode='replicate')
        inp = torch.cat([img, torch.full_like(img, sigma)], dim=1)
        with torch.no_grad():
            out = _drunet_model(inp)
        return out[..., :h, :w].flatten()

    noise_level = max(float(noise_level), 1e-3)
    sigmas = np.logspace(np.log10(max(sigma_max, noise_level)),
                         np.log10(noise_level), max(int(num_iters), 1))

    z = u0.clamp(0, 1)
    for sigma in sigmas:
        mu = lambda_reg * noise_level ** 2 / sigma ** 2
        x = cg_solve(Aty + mu * z, z, mu)
        z = denoise(x, float(sigma))

    return (lo + span * z).cpu().numpy().reshape(shape)


def dps(
    matrix,
    measurement,
    shape,
    guidance_scale=10.0,
    num_steps=100,
    n_samples=4,
    grad_clip=0.0,
    prior='auto',
    **_,
):
    """
    Diffusion Posterior Sampling.

    Guides a pretrained diffusion prior with the measurement likelihood
    gradient at each reverse-diffusion step (Chung et al., 2023):

        x_{t-1} = DDIM(x_t) - guidance_scale * grad_{x_t} ||y_u - A x0_hat(x_t)||

    on the unit-range problem of :func:`_unit_problem`, so the step does not
    depend on the detector units or the number of patterns; the result is
    mapped back to the pseudo-inverse scale.

    Parameters
    ----------
    matrix : (n_patterns, n_pixels) array
        Measurement matrix.
    measurement : (n_patterns,) array
        Detector measurements.
    shape : tuple
        Output image shape.
    guidance_scale : float
        Step on the residual-norm gradient, zeta in the DPS paper. The
        paper's ~1 is for 256x256 images and ~1000 steps; at 16-128 px and
        50-100 steps the pull towards the data needs ~10 (on a full 16x16
        Hadamard: zeta 1 -> correlation 0.13 with the truth, 10 -> 0.999,
        100 overshoots -> 0.99 with a larger residual).
    num_steps : int
        Number of diffusion steps.
    n_samples : int
        Number of posterior samples to average.
    grad_clip : float
        Per-pixel gradient clipping; 0 (default) disables it.
    prior : str
        'auto', 'mnist' or 'pcam' (see :data:`DIFFUSION_PRIORS`). The
        diffusion runs at the prior's resolution and the Tweedie estimate is
        resampled to ``shape`` for the likelihood.
    """
    try:
        import torch
    except ImportError:
        raise ImportError("DPS requires PyTorch. Install with: pip install torch")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = _load_diffusion(prior, shape, 'DPS', device)
    image_size = model.image_size  # diffusion grid
    target = tuple(shape)          # reconstruction grid

    # Unit-range problem: A has unit norm, image u in [0, 1]
    A, y_u, lo, span, _ = _unit_problem(matrix, measurement, device)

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

        current_guidance = guidance_scale

        # Tweedie estimate on the diffusion grid
        x_0_pred = (x_t - sqrt_one_minus_alpha_t * eps) / sqrt_alpha_t

        # Resample to the reconstruction grid and convert to [0, 1]
        x_0_01 = (_resample(x_0_pred, target) + 1) / 2

        # DPS loss: residual norm per sample (not squared), summed over the
        # independent samples so each gets its own gradient
        residual = y_u.unsqueeze(0) - x_0_01.reshape(n_samples, -1) @ A.T
        total_loss = residual.norm(dim=1).sum()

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

    # Back to the reconstruction grid, [0, 1], posterior mean, detector scale
    x_out = (_resample(x_t, target).squeeze(1) + 1) / 2
    x_out = x_out.clamp(0, 1)
    x_out = lo + span * x_out.mean(dim=0)

    return x_out.detach().cpu().numpy().reshape(shape)


def dds(
    matrix,
    measurement,
    shape,
    num_steps=100,
    n_samples=4,
    cg_iters=20,
    prior='auto',
    **_,
):
    """
    Decomposed Diffusion Sampling (DDNM-style).

    When the reconstruction grid is larger than the diffusion model resolution,
    the Tweedie estimate follows:
        x_0_hat = U( (D(x_t) - sqrt(1-alpha_t) * eps(D(x_t), t)) / sqrt(alpha_t) )

    where D() downsamples to the diffusion model resolution and U() upsamples
    back to the reconstruction grid. The projection onto the measurement
    subspace is performed at full resolution.

    When resolutions match, the standard approach is used.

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
    prior : str
        'auto', 'mnist' or 'pcam' (see :data:`DIFFUSION_PRIORS`). The
        diffusion runs at the prior's resolution; the Tweedie estimate is
        resampled to ``shape``, projected there, and only the correction is
        resampled back, so detail the measurement cannot see is kept.
    """
    try:
        import torch
    except ImportError:
        raise ImportError("DDS requires PyTorch. Install with: pip install torch")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = _load_diffusion(prior, shape, 'DDS', device)
    diff_size = model.image_size  # diffusion grid (e.g., 32 for MNIST)
    target = tuple(shape)          # reconstruction grid (e.g., 128)
    m = matrix.shape[0]

    # Check if reconstruction is larger than diffusion model resolution
    needs_updown = max(target) > diff_size

    # Unit-range problem: A has unit norm, image u in [0, 1]. For Hadamard
    # the normalised rows are orthonormal, so the projection is exact.
    H, y, lo, span, _ = _unit_problem(matrix, measurement, device)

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

    # Step size for subsampled diffusion
    step_size = max(1, model.num_timesteps // num_steps)
    timesteps = list(range(model.num_timesteps - 1, -1, -step_size))
    if timesteps[-1] != 0:
        timesteps.append(0)

    # Initialize x_t: at full resolution if upsampling needed, else at diffusion resolution
    if needs_updown:
        x_t = torch.randn(n_samples, 1, *target, device=device)
    else:
        x_t = torch.randn(n_samples, 1, diff_size, diff_size, device=device)

    # Store final projection at full resolution
    x_0_proj = None

    for t in timesteps:
        t_tensor = torch.tensor([t], device=device)

        sqrt_alpha = model.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha = model.sqrt_one_minus_alphas_cumprod[t]

        if needs_updown:
            # === Hybrid approach: x_0_hat = U( (D(x_t) - sqrt(1-alpha) * eps(D(x_t))) / sqrt(alpha) )
            # 1. D(x_t): Downsample x_t to diffusion resolution
            x_t_down = _resample(x_t, (diff_size, diff_size))

            # 2. Predict noise at diffusion resolution
            with torch.no_grad():
                t_batch = t_tensor.float().expand(n_samples)
                eps = model.model(x_t_down, t_batch)

            # 3. Tweedie estimate at diffusion resolution
            x_0_pred_down = (x_t_down - sqrt_one_minus_alpha * eps) / sqrt_alpha
            x_0_pred_down = x_0_pred_down.clamp(-1, 1)

            # 4. U(): Upsample Tweedie estimate to full reconstruction resolution
            x_0_pred = _resample(x_0_pred_down, target)

            # Convert to [0, 1] for projection
            x_0_img = (x_0_pred + 1) / 2

            # Project each sample onto measurement-consistent subspace at full resolution
            x_0_proj = torch.empty_like(x_0_img)
            for s in range(n_samples):
                x_0_flat = x_0_img[s].flatten()
                x_0_proj[s] = project_to_measurement(x_0_flat, y).reshape(x_0_img.shape[1:])
            x_0_proj = x_0_proj.clamp(0, 1)

            # Convert projected result back to [-1, 1] for DDIM update
            x_0_corrected = 2 * x_0_proj - 1

            # Re-noise to x_{t-1} at full resolution
            if t > 0:
                t_prev = max(0, t - step_size)
                sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
                sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

                noise = torch.randn_like(x_t)
                x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
            else:
                x_t = x_0_corrected
        else:
            # === Standard approach: diffusion at native resolution
            # Predict noise for all samples
            with torch.no_grad():
                t_batch = t_tensor.float().expand(n_samples)
                eps = model.model(x_t, t_batch)

            # Estimate x_0
            x_0_pred = (x_t - sqrt_one_minus_alpha * eps) / sqrt_alpha
            x_0_pred = x_0_pred.clamp(-1, 1)

            # Tweedie estimate on the reconstruction grid, in [0, 1]
            x_0_img = (_resample(x_0_pred, target) + 1) / 2

            # Project each sample onto measurement-consistent subspace
            x_0_proj = torch.empty_like(x_0_img)
            for s in range(n_samples):
                x_0_flat = x_0_img[s].flatten()
                x_0_proj[s] = project_to_measurement(x_0_flat, y).reshape(x_0_img.shape[1:])
            x_0_proj = x_0_proj.clamp(0, 1)

            # Lift only the correction back to the diffusion grid
            correction = _resample(x_0_proj - x_0_img, (diff_size, diff_size))
            x_0_corrected = (x_0_pred + 2 * correction).clamp(-1, 1)

            # Re-noise to x_{t-1}
            if t > 0:
                t_prev = max(0, t - step_size)
                sqrt_alpha_prev = model.sqrt_alphas_cumprod[t_prev]
                sqrt_one_minus_alpha_prev = model.sqrt_one_minus_alphas_cumprod[t_prev]

                noise = torch.randn_like(x_t)
                x_t = sqrt_alpha_prev * x_0_corrected + sqrt_one_minus_alpha_prev * noise
            else:
                x_t = x_0_corrected

    # Final result: measurement-consistent, at full resolution
    x_out = lo + span * x_0_proj.squeeze(1).mean(dim=0)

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
