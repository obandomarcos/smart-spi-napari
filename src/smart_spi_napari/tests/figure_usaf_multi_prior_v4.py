#!/usr/bin/env python3
"""
Publication-ready USAF comparison with multiple diffusion priors (PCam and MNIST).

Uses smoother step scheduling for better diffusion method performance.

Usage:
    python -m oap.pcam.figure_usaf_multi_prior_v4 --dps_steps 1000 --dds_steps 1000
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
from ..processors.reconstruction import reconstruct, _load_diffusion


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


class TiledNetwork(torch.nn.Module):
    """Noise estimate of a small network on a larger image: the network is applied to
    tiles of its own size, with the tile grid shifted at random (circularly) at every call."""

    def __init__(self, network, size):
        super().__init__()
        self.network, self.size = network, size

    def forward(self, x, t):
        s, k, n = self.size, x.shape[-1] // self.size, x.shape[0]
        shift = torch.randint(0, s, (2,)).tolist()
        x = torch.roll(x, shift, dims=(-2, -1))
        tiles = x.reshape(n, 1, k, s, k, s).permute(0, 2, 4, 1, 3, 5).reshape(n * k * k, 1, s, s)
        eps = self.network(tiles, t.repeat_interleave(k * k))
        eps = eps.reshape(n, k, k, 1, s, s).permute(0, 3, 1, 4, 2, 5).reshape(n, 1, k * s, k * s)
        return torch.roll(eps, [-v for v in shift], dims=(-2, -1))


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

    # Tiling: the plugin's MNIST prior (32x32) applied to 2x2 tiles of the 64x64 image,
    # so the plugin's DPS/DDS run on the full grid with all patterns
    if mnist_model:
        tiled_prior = _load_diffusion('mnist', (n, n), 'DPS', device)
        tiled_prior.model = TiledNetwork(tiled_prior.model, tiled_prior.image_size)
        tiled_prior.image_size = n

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

        # Measurement model on each prior's own grid, so that the plugin's DPS/DDS never resize
        # the image. The factor 2 keeps the rows of H orthonormal; y gets the same factor.
        # The plugin scales y to images in [0, 1] itself.
        H_img = H_torch.reshape(-1, 1, n, n)
        # PCam (128x128): each USAF pixel is the average of 2x2 prior pixels
        H_pcam = (F.interpolate(H_img, scale_factor=2, mode='nearest').flatten(1) / 2).cpu().numpy()
        y_pcam = 2 * y
        # MNIST: tiled on the 64x64 grid, so H and y are used as they are
        H_mnist, y_mnist = H_torch.cpu().numpy(), y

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
            recon = torch.from_numpy(reconstruct(
                H_pcam, y_pcam, (128, 128), 'dps', prior='pcam',
                guidance_scale=dps_guidance,
                num_steps=dps_steps,
                n_samples=n_samples,
                grad_clip=1.0,  # per pixel, as in v2
            )).float()
            recon = F.avg_pool2d(recon[None, None], 2)[0, 0]  # to 64x64
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DPS (PCam)'] = recon_np
            results['metrics'][ratio]['DPS (PCam)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

            print(f"  DDS (PCam, {dds_steps} steps)...")
            recon = torch.from_numpy(reconstruct(
                H_pcam, y_pcam, (128, 128), 'dds', prior='pcam',
                num_steps=dds_steps,
                n_samples=n_samples,
            )).float()
            recon = F.avg_pool2d(recon[None, None], 2)[0, 0]  # to 64x64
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
            recon = torch.from_numpy(reconstruct(
                H_mnist, y_mnist, (n, n), 'dps', prior='mnist',
                guidance_scale=dps_guidance,
                num_steps=min(dps_steps, mnist_model.num_timesteps),
                n_samples=n_samples,
                grad_clip=1.0,  # per pixel, as in v2
            )).float()
            recon_np = recon.cpu().numpy()
            recon_np = optimal_scale_normalize(recon_np, reference)
            psnr = compute_psnr(recon_np, reference)
            ssim = compute_ssim(recon_np, reference)
            results['reconstructions'][ratio]['DPS (MNIST)'] = recon_np
            results['metrics'][ratio]['DPS (MNIST)'] = {'psnr': psnr, 'ssim': ssim}
            print(f"    PSNR: {psnr:.2f} dB, SSIM: {ssim:.3f}")

            print(f"  DDS (MNIST, {dds_steps} steps)...")
            recon = torch.from_numpy(reconstruct(
                H_mnist, y_mnist, (n, n), 'dds', prior='mnist',
                num_steps=min(dds_steps, mnist_model.num_timesteps),
                n_samples=n_samples,
            )).float()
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
