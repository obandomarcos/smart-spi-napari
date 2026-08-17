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
'''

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


def dpir(matrix, measurement, shape, **_):
    """
    Deep Plug-and-Play Image Restoration.

    Not implemented yet. Would swap the TV prox in :func:`tv` for a pretrained
    denoiser (e.g. DRUNet) applied at a decreasing noise level.
    """
    raise NotImplementedError(
        "DPIR is not implemented yet. Use backprojection, ridge or TV."
    )


def dps(matrix, measurement, shape, **_):
    """
    Diffusion Posterior Sampling.

    Not implemented yet. Would guide a pretrained diffusion prior with the
    measurement likelihood gradient at each reverse-diffusion step.
    """
    raise NotImplementedError(
        "DPS is not implemented yet. Use backprojection, ridge or TV."
    )


def dds(matrix, measurement, shape, **_):
    """
    Decomposed Diffusion Sampling.

    Not implemented yet. Would run the reverse diffusion in a decomposed
    subspace, with a Krylov data-consistency solve per step.
    """
    raise NotImplementedError(
        "DDS is not implemented yet. Use backprojection, ridge or TV."
    )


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
