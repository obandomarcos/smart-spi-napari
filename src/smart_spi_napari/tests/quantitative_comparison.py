#!/usr/bin/env python3
"""
Quantitative comparison of all reconstruction methods on PatchCamelyon.

This experiment:
1. Loads test images from PatchCamelyon (128x128 grayscale, ground truth available)
2. Simulates Hadamard SPI measurements at various sampling ratios
3. Reconstructs using all methods (Backprojection, Ridge, TV, DPIR, DPS, DDS)
4. Computes PSNR, SSIM against ground truth
5. Averages over multiple test images
6. Creates publication-quality figures and tables

Usage:
    python -m oap.pcam.quantitative_comparison --device cuda --n_images 100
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
import json

from .data import PatchCamelyonDataset
from .reconstruction_methods import (
    backprojection,
    ridge_regression,
    tv_reconstruction,
    dpir_reconstruction,
    dps_reconstruction,
    dds_reconstruction,
    dps_reconstruction_dpm,
    dds_reconstruction_dpm,
    compute_metrics
)

# Publication-quality figure settings
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})


def simulate_spi_measurements(
    image: torch.Tensor,
    H: torch.Tensor,
    noise_std: float = 0.0,
    differential: bool = True,
) -> torch.Tensor:
    """
    Simulate SPI measurements with differential sensing.

    Differential sensing removes DC component by measuring with both
    positive and negative Hadamard patterns:
        y = (I_pos - I_neg) = H @ x

    where:
        H_pos = (H + 1) / 2   (maps +1 → 1, -1 → 0)
        H_neg = (1 - H) / 2   (maps +1 → 0, -1 → 1)

    Noise is added independently to each measurement before subtraction.

    Args:
        image: (H, W) ground truth image in [0, 1]
        H: (m, n) measurement matrix (selected Hadamard rows, ±1/sqrt(n))
        noise_std: Measurement noise standard deviation
        differential: If True, use differential sensing (default).

    Returns:
        y: (m,) measurements
    """
    x = image.flatten()

    if differential:
        # Differential sensing with independent noise on pos/neg
        scale = torch.sqrt(torch.tensor(H.shape[1], dtype=H.dtype, device=H.device))
        H_unnorm = H * scale  # Values ±1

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


def run_single_image(
    image: torch.Tensor,
    H: torch.Tensor,
    device: str,
    diffusion_model=None,
    drunet_denoiser=None,
    noise_std: float = 0.01,
    dps_steps: int = 200,
    dps_guidance: float = 1.0,
    dds_steps: int = 200,
    use_dpm_solver: bool = False,
    dpm_solver_order: int = 2,
) -> Dict[str, Dict]:
    """
    Run all reconstruction methods on a single image.

    Args:
        image: (H, W) ground truth image
        H: (m, n) measurement matrix
        device: Torch device
        diffusion_model: Trained diffusion model for DPS/DDS
        drunet_denoiser: DRUNet denoiser for DPIR
        noise_std: Measurement noise level
        dps_steps: Number of DPS steps (default: 200 for DDPM)
        dps_guidance: DPS blending weight (0=prior, 1=projection)
        dds_steps: Number of DDS steps (default: 200 for DDPM)
        use_dpm_solver: Use DPM-Solver sampler instead of DDPM (default: False)
        dpm_solver_order: DPM-Solver order (1 or 2, default: 2)

    Returns:
        Dictionary with method_name -> {'recon': image, 'metrics': dict}
    """
    results = {}
    image_size = image.shape[0]

    # Simulate measurements
    y = simulate_spi_measurements(image, H, noise_std)

    gt = image.cpu().numpy()

    # 1. Backprojection
    # NOTE: Use optimal scaling normalization
    recon = backprojection(y, H, image_size=image_size).cpu().numpy()
    recon_np = optimal_scale_normalize(recon, gt).clip(0, 1)
    metrics = compute_metrics(torch.from_numpy(recon_np), torch.from_numpy(gt), compute_lpips=False)
    results['Backprojection'] = {'recon': recon_np, 'metrics': metrics}

    # 2. Total Variation
    # NOTE: Use optimal scaling normalization
    recon = tv_reconstruction(y, H, image_size=image_size, lambda_tv=1e-4,
                              num_iters=300, lr=0.01, show_progress=False).cpu().numpy()
    recon_np = optimal_scale_normalize(recon, gt).clip(0, 1)
    metrics = compute_metrics(torch.from_numpy(recon_np), torch.from_numpy(gt), compute_lpips=False)
    results['TV'] = {'recon': recon_np, 'metrics': metrics}

    # 3. DPIR (if available)
    # NOTE: Use optimal scaling normalization
    if drunet_denoiser is not None:
        try:
            recon = dpir_reconstruction(
                y, H, drunet_denoiser, image_size=image_size,
                num_iters=50, lambda_reg=0.5, show_progress=False
            )
            recon_np = optimal_scale_normalize(recon.cpu().numpy(), gt).clip(0, 1)
            metrics = compute_metrics(torch.from_numpy(recon_np), torch.from_numpy(gt), compute_lpips=False)
            results['DPIR'] = {'recon': recon_np, 'metrics': metrics}
        except Exception as e:
            results['DPIR'] = None

    # 4. DPS (if diffusion model available)
    # NOTE: Use optimal scaling normalization
    if diffusion_model is not None:
        try:
            if use_dpm_solver:
                recon = dps_reconstruction_dpm(
                    y, H, diffusion_model,
                    image_size=image_size,
                    guidance_scale=dps_guidance,
                    num_steps=dps_steps,
                    solver_order=dpm_solver_order,
                    show_progress=False
                )
            else:
                recon = dps_reconstruction(
                    y, H, diffusion_model,
                    image_size=image_size,
                    guidance_scale=dps_guidance,
                    num_steps=dps_steps,
                    show_progress=False
                )
            recon_np = optimal_scale_normalize(recon.cpu().numpy(), gt).clip(0, 1)
            metrics = compute_metrics(torch.from_numpy(recon_np), torch.from_numpy(gt), compute_lpips=False)
            results['DPS'] = {'recon': recon_np, 'metrics': metrics}
        except Exception as e:
            print(f"DPS failed: {e}")
            results['DPS'] = None

    # 5. DDS (if diffusion model available)
    # NOTE: Use optimal scaling normalization
    if diffusion_model is not None:
        try:
            if use_dpm_solver:
                recon = dds_reconstruction_dpm(
                    y, H, diffusion_model,
                    image_size=image_size,
                    num_steps=dds_steps,
                    solver_order=dpm_solver_order,
                    show_progress=False
                )
            else:
                recon = dds_reconstruction(
                    y, H, diffusion_model,
                    image_size=image_size,
                    num_steps=dds_steps,
                    show_progress=False
                )
            recon_np = optimal_scale_normalize(recon.cpu().numpy(), gt).clip(0, 1)
            metrics = compute_metrics(torch.from_numpy(recon_np), torch.from_numpy(gt), compute_lpips=False)
            results['DDS'] = {'recon': recon_np, 'metrics': metrics}
        except Exception as e:
            print(f"DDS failed: {e}")
            results['DDS'] = None

    return results


def run_quantitative_comparison(
    data_root: str = 'data/pcam',
    output_dir: str = 'results/pcam_quantitative',
    sampling_ratios: List[float] = [0.05, 0.10, 0.20, 0.30],
    n_images: int = 100,
    noise_std: float = 0.01,
    device: str = 'cuda',
    model_path: str = 'models/pcam/20260803_211246/final_model.pt',
    dps_steps: int = 200,
    dps_guidance: float = 1.0,
    dds_steps: int = 200,
    use_dpm_solver: bool = False,
    dpm_solver_order: int = 2,
    use_ema: bool = True,
    seed: int = 42,
):
    """
    Run comprehensive quantitative comparison.

    Args:
        data_root: Path to PatchCamelyon data
        output_dir: Output directory for results
        sampling_ratios: List of sampling ratios to test
        n_images: Number of test images to evaluate
        noise_std: Measurement noise level
        device: Torch device
        model_path: Path to trained diffusion model
        dps_steps: Number of DPS steps (default: 200 for DDPM)
        dps_guidance: DPS blending weight (0=prior, 1=projection)
        dds_steps: Number of DDS steps (default: 200 for DDPM)
        use_dpm_solver: Use DPM-Solver sampler instead of DDPM (default: False)
        dpm_solver_order: DPM-Solver order (1 or 2, default: 2)
        use_ema: Use EMA weights for diffusion model (default: True)
        seed: Random seed
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    print("Loading PatchCamelyon test dataset...")
    test_dataset = PatchCamelyonDataset(
        split='test',
        root=data_root,
        target_size=128,
        cache_in_memory=True,
        device=device
    )

    image_size = 128
    n = image_size * image_size

    # Randomly select test images
    n_images = min(n_images, len(test_dataset))
    test_indices = np.random.choice(len(test_dataset), n_images, replace=False)

    # Load diffusion model
    diffusion_model = None
    if model_path and Path(model_path).exists():
        print(f"Loading diffusion model from {model_path}...")
        try:
            from ..processors.diffusion_pcam import DiffusionModelPCam
            diffusion_model = DiffusionModelPCam.from_checkpoint(
                model_path, device=device, use_ema=use_ema
            )
            diffusion_model.eval()
            print(f"Loaded diffusion model" + (" (EMA weights)" if use_ema else ""))
        except Exception as e:
            print(f"Failed to load diffusion model: {e}")

    # Load DRUNet denoiser
    drunet_denoiser = None
    drunet_path = Path("data/zenodo_18412991/pretrained/drunet_gray.pth")
    if drunet_path.exists():
        print(f"Loading DRUNet denoiser from {drunet_path}...")
        try:
            from .reconstruction_methods import DRUNetDenoiser
            drunet_denoiser = DRUNetDenoiser(device=device, pretrained_path=str(drunet_path))
            drunet_denoiser.load_pretrained()
            print("Loaded DRUNet denoiser")
        except Exception as e:
            print(f"Failed to load DRUNet denoiser: {e}")
    else:
        print(f"DRUNet weights not found at {drunet_path}, skipping DPIR")

    # Compute Hadamard matrix
    print("Computing Hadamard matrix...")
    H_full = hadamard(n).astype(np.float32)
    image_size = 128  # PCam image size

    # 2D sequency ordering for square mask selection
    def compute_sequency(row):
        signs = (row > 0).astype(int)
        return np.sum(np.abs(np.diff(signs)))

    # Build 2D sequency lookup: sequency_order_2d[sy, sx] = flat index
    sequency_order_2d = np.zeros((image_size, image_size), dtype=int)
    for flat_idx in range(n):
        # Get the 2D pattern by reshaping
        pattern_2d = H_full[flat_idx].reshape(image_size, image_size)
        # Compute horizontal and vertical sequency
        sx = compute_sequency(pattern_2d[0, :])  # horizontal
        sy = compute_sequency(pattern_2d[:, 0])  # vertical
        sequency_order_2d[sy, sx] = flat_idx

    # Results storage: {ratio: {method: [metrics_per_image]}}
    all_results = {ratio: {} for ratio in sampling_ratios}

    # Determine available methods
    methods = ['Backprojection', 'TV']
    if drunet_denoiser is not None:
        methods.append('DPIR')
    if diffusion_model is not None:
        methods.extend(['DPS', 'DDS'])

    for method in methods:
        for ratio in sampling_ratios:
            all_results[ratio][method] = {'psnr': [], 'ssim': [], 'mse': []}

    sampler_name = "DPM-Solver" if use_dpm_solver else "DDPM"
    print(f"\n{'='*80}")
    print(f"Quantitative Comparison on PatchCamelyon")
    print(f"{'='*80}")
    print(f"Test images: {n_images}")
    print(f"Sampling ratios: {[f'{r*100:.0f}%' for r in sampling_ratios]}")
    print(f"Methods: {methods}")
    print(f"Noise std: {noise_std}")
    print(f"Sampler: {sampler_name}" + (f" (order={dpm_solver_order})" if use_dpm_solver else ""))
    print(f"DPS: steps={dps_steps}, guidance={dps_guidance}")
    print(f"DDS: steps={dds_steps}")
    print(f"{'='*80}\n")

    # Store example reconstructions for visualization
    example_results = {ratio: {} for ratio in sampling_ratios}
    example_gt = None
    example_idx = test_indices[0]

    # Process each sampling ratio
    for ratio in sampling_ratios:
        n_patterns = int(ratio * n)
        # Square subsetting: select k×k block in 2D sequency space
        k = int(np.sqrt(n_patterns))
        indices_2d = sequency_order_2d[:k, :k]
        indices = indices_2d.ravel()
        H = (H_full[indices] / np.sqrt(n)).astype(np.float32)
        H_torch = torch.from_numpy(H).to(device)

        print(f"\n--- Sampling ratio: {ratio*100:.0f}% ({n_patterns} patterns) ---")

        for i, img_idx in enumerate(tqdm(test_indices, desc=f"Processing {ratio*100:.0f}%")):
            image, _ = test_dataset[img_idx]
            image = image.to(device)

            # Store ground truth for example
            if i == 0:
                example_gt = image.cpu().numpy()

            # Run all methods
            results = run_single_image(
                image, H_torch, device,
                diffusion_model=diffusion_model,
                drunet_denoiser=drunet_denoiser,
                noise_std=noise_std,
                dps_steps=dps_steps,
                dps_guidance=dps_guidance,
                dds_steps=dds_steps,
                use_dpm_solver=use_dpm_solver,
                dpm_solver_order=dpm_solver_order
            )

            # Collect metrics
            for method in methods:
                if results.get(method) is not None:
                    metrics = results[method]['metrics']
                    all_results[ratio][method]['psnr'].append(metrics['psnr'])
                    all_results[ratio][method]['ssim'].append(metrics['ssim'])
                    all_results[ratio][method]['mse'].append(metrics['mse'])

                    # Store example reconstruction
                    if i == 0:
                        example_results[ratio][method] = results[method]['recon']

    # Compute statistics
    stats = {ratio: {} for ratio in sampling_ratios}
    for ratio in sampling_ratios:
        for method in methods:
            if all_results[ratio][method]['psnr']:
                psnrs = all_results[ratio][method]['psnr']
                ssims = [s for s in all_results[ratio][method]['ssim'] if s is not None]
                stats[ratio][method] = {
                    'psnr_mean': np.mean(psnrs),
                    'psnr_std': np.std(psnrs),
                    'ssim_mean': np.mean(ssims) if ssims else None,
                    'ssim_std': np.std(ssims) if ssims else None,
                    'n_samples': len(psnrs)
                }

    # Print summary table
    print_summary_table(stats, methods, sampling_ratios)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save statistics
    stats_file = output_path / f"stats_{timestamp}.json"
    with open(stats_file, 'w') as f:
        # Convert to serializable format
        stats_serializable = {}
        for ratio in sampling_ratios:
            stats_serializable[str(ratio)] = stats[ratio]
        json.dump(stats_serializable, f, indent=2)
    print(f"\nSaved statistics to {stats_file}")

    # Save individual images for visual comparison (especially useful for n_images=1)
    if n_images == 1:
        save_visual_comparison_images(example_gt, example_results, methods, sampling_ratios,
                                      output_path, timestamp)

    # Create figures
    create_psnr_figure(stats, methods, sampling_ratios, output_path, timestamp)
    create_visual_comparison(example_gt, example_results, methods, sampling_ratios,
                            output_path, timestamp)
    create_boxplot_figure(all_results, methods, sampling_ratios, output_path, timestamp)

    return stats, all_results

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


def print_summary_table(stats, methods, sampling_ratios):
    """Print summary table of results."""
    print("\n" + "="*100)
    print("PSNR Summary (dB) - Mean ± Std")
    print("="*100)

    # Header
    header = f"{'Method':<15}"
    for ratio in sampling_ratios:
        header += f"{ratio*100:>20.0f}%"
    print(header)
    print("-"*100)

    # Data rows
    for method in methods:
        row = f"{method:<15}"
        for ratio in sampling_ratios:
            if method in stats[ratio]:
                mean = stats[ratio][method]['psnr_mean']
                std = stats[ratio][method]['psnr_std']
                row += f"{mean:>12.2f} ± {std:<5.2f}"
            else:
                row += f"{'N/A':>20}"
        print(row)

    print("="*100)

    # SSIM table
    print("\nSSIM Summary - Mean ± Std")
    print("="*100)
    print(header)
    print("-"*100)

    for method in methods:
        row = f"{method:<15}"
        for ratio in sampling_ratios:
            if method in stats[ratio] and stats[ratio][method]['ssim_mean'] is not None:
                mean = stats[ratio][method]['ssim_mean']
                std = stats[ratio][method]['ssim_std']
                row += f"{mean:>12.4f} ± {std:<5.4f}"
            else:
                row += f"{'N/A':>20}"
        print(row)

    print("="*100)


def create_psnr_figure(stats, methods, sampling_ratios, output_path, timestamp):
    """Create publication-quality PSNR/SSIM vs sampling ratio figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Publication-quality colors and markers
    style = {
        'Backprojection': {'color': '#7f7f7f', 'marker': 's', 'linestyle': '--'},
        'Ridge': {'color': '#1f77b4', 'marker': '^', 'linestyle': '--'},
        'TV': {'color': '#2ca02c', 'marker': 'v', 'linestyle': '-.'},
        'DPIR': {'color': '#ff7f0e', 'marker': 'D', 'linestyle': '-'},
        'DPS': {'color': '#d62728', 'marker': 'o', 'linestyle': '-'},
        'DDS': {'color': '#9467bd', 'marker': 'p', 'linestyle': '-'},
    }

    ratios_pct = [r * 100 for r in sampling_ratios]

    # PSNR plot
    for method in methods:
        means = []
        stds = []
        for ratio in sampling_ratios:
            if method in stats[ratio]:
                means.append(stats[ratio][method]['psnr_mean'])
                stds.append(stats[ratio][method]['psnr_std'])
            else:
                means.append(np.nan)
                stds.append(0)

        s = style.get(method, {'color': '#000000', 'marker': 'o', 'linestyle': '-'})
        ax1.errorbar(ratios_pct, means, yerr=stds,
                    marker=s['marker'], linestyle=s['linestyle'],
                    color=s['color'], linewidth=2, markersize=9, label=method,
                    markeredgecolor='white', markeredgewidth=1.2,
                    capsize=3, capthick=1.5, elinewidth=1.2, alpha=0.9)

    ax1.set_xlabel('Sampling Ratio (%)', fontsize=14, fontweight='medium')
    ax1.set_ylabel('PSNR (dB)', fontsize=14, fontweight='medium')
    ax1.tick_params(axis='both', which='major', labelsize=12)
    ax1.legend(loc='upper left', fontsize=11, framealpha=0.95, edgecolor='none')
    ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # SSIM plot
    for method in methods:
        means = []
        stds = []
        for ratio in sampling_ratios:
            if method in stats[ratio] and stats[ratio][method]['ssim_mean'] is not None:
                means.append(stats[ratio][method]['ssim_mean'])
                stds.append(stats[ratio][method]['ssim_std'])
            else:
                means.append(np.nan)
                stds.append(0)

        s = style.get(method, {'color': '#000000', 'marker': 'o', 'linestyle': '-'})
        ax2.errorbar(ratios_pct, means, yerr=stds,
                    marker=s['marker'], linestyle=s['linestyle'],
                    color=s['color'], linewidth=2, markersize=9, label=method,
                    markeredgecolor='white', markeredgewidth=1.2,
                    capsize=3, capthick=1.5, elinewidth=1.2, alpha=0.9)

    ax2.set_xlabel('Sampling Ratio (%)', fontsize=14, fontweight='medium')
    ax2.set_ylabel('SSIM', fontsize=14, fontweight='medium')
    ax2.tick_params(axis='both', which='major', labelsize=12)
    ax2.legend(loc='upper left', fontsize=11, framealpha=0.95, edgecolor='none')
    ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.tight_layout()

    for ext in ['png', 'pdf']:
        out_file = output_path / f"psnr_ssim_curves_{timestamp}.{ext}"
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")
    plt.close()


def save_visual_comparison_images(gt, example_results, methods, sampling_ratios, output_path, timestamp):
    """Save individual images for visual comparison figure."""
    from PIL import Image

    # Create subdirectory for images
    img_dir = output_path / f"visual_comparison_images_{timestamp}"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Save ground truth
    gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-8)
    gt_uint8 = (gt * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(gt_uint8, mode='L').save(img_dir / "ground_truth.png")
    print(f"Saved: {img_dir / 'ground_truth.png'}")

    # Save reconstructions for each method and ratio
    for ratio in sampling_ratios:
        ratio_str = f"{int(ratio * 100):02d}pct"
        for method in methods:
            if method in example_results[ratio] and example_results[ratio][method] is not None:
                recon = example_results[ratio][method]
                if isinstance(recon, dict):
                    recon = recon['recon']
                
                recon = (recon - recon.min()) / (recon.max() - recon.min() + 1e-8)
                recon_uint8 = (recon * 255).clip(0, 255).astype(np.uint8)

                # Compute PSNR
                mse = np.mean((recon - gt) ** 2)
                psnr = 10 * np.log10(1.0 / mse) if mse > 0 else np.inf

                # Save with method name, ratio, and PSNR in filename
                method_clean = method.lower().replace(' ', '_')
                filename = f"{method_clean}_{ratio_str}_psnr{psnr:.2f}.png"
                Image.fromarray(recon_uint8, mode='L').save(img_dir / filename)

    print(f"Saved {len(methods) * len(sampling_ratios)} reconstruction images to {img_dir}")


def create_visual_comparison(gt, example_results, methods, sampling_ratios, output_path, timestamp):
    """Create visual comparison figure."""
    n_methods = len(methods)
    n_ratios = len(sampling_ratios)

    fig, axes = plt.subplots(n_methods + 1, n_ratios + 1,
                             figsize=(2.5 * (n_ratios + 1), 2.5 * (n_methods + 1)))

    # Ground truth in top-left
    axes[0, 0].imshow(gt, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Ground Truth', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # Sampling ratio headers
    for j, ratio in enumerate(sampling_ratios):
        axes[0, j + 1].text(0.5, 0.5, f'{ratio*100:.0f}%',
                           ha='center', va='center', fontsize=14, fontweight='bold',
                           transform=axes[0, j + 1].transAxes)
        axes[0, j + 1].axis('off')

    # Method labels and reconstructions
    for i, method in enumerate(methods):
        # Method label
        axes[i + 1, 0].text(0.5, 0.5, method,
                           ha='center', va='center', fontsize=14, fontweight='bold',
                           transform=axes[i + 1, 0].transAxes)
        axes[i + 1, 0].axis('off')

        # Reconstructions
        for j, ratio in enumerate(sampling_ratios):
            ax = axes[i + 1, j + 1]

            if method in example_results[ratio]:
                recon = example_results[ratio][method]
                ax.imshow(recon, cmap='gray', vmin=0, vmax=1)

                # Compute PSNR for this example
                mse = np.mean((recon - gt) ** 2)
                psnr = 10 * np.log10(1.0 / mse) if mse > 0 else np.inf

                ax.text(0.5, 0.02, f'{psnr:.1f} dB',
                       transform=ax.transAxes, ha='center', va='bottom',
                       fontsize=12, color='white', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
            else:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center',
                       fontsize=12, color='gray', transform=ax.transAxes)
            ax.axis('off')

    plt.tight_layout()

    for ext in ['png', 'pdf']:
        out_file = output_path / f"visual_comparison_{timestamp}.{ext}"
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")
    plt.close()


def create_boxplot_figure(all_results, methods, sampling_ratios, output_path, timestamp):
    """Create boxplot figure showing distribution of PSNR values."""
    n_ratios = len(sampling_ratios)

    fig, axes = plt.subplots(1, n_ratios, figsize=(4 * n_ratios, 5), sharey=True)

    if n_ratios == 1:
        axes = [axes]

    colors = {
        'Backprojection': '#1f77b4',
        'Ridge': '#ff7f0e',
        'TV': '#2ca02c',
        'DPIR': '#d62728',
        'DPS': '#9467bd',
        'DDS': '#e377c2'
    }

    for idx, ratio in enumerate(sampling_ratios):
        ax = axes[idx]

        data = []
        labels = []
        box_colors = []

        for method in methods:
            if all_results[ratio][method]['psnr']:
                data.append(all_results[ratio][method]['psnr'])
                labels.append(method)
                box_colors.append(colors.get(method, '#333333'))

        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)

            for patch, color in zip(bp['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax.set_title(f'{ratio*100:.0f}% Sampling', fontsize=12, fontweight='bold')
        ax.set_ylabel('PSNR (dB)' if idx == 0 else '')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    for ext in ['png', 'pdf']:
        out_file = output_path / f"psnr_boxplot_{timestamp}.{ext}"
        plt.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"Saved: {out_file}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Quantitative comparison on PatchCamelyon')

    parser.add_argument('--data_root', type=str, default='data/pcam',
                       help='Path to PatchCamelyon data')
    parser.add_argument('--output_dir', type=str, default='results/pcam_quantitative',
                       help='Output directory')
    parser.add_argument('--ratios', type=float, nargs='+',
                       default=[0.05, 0.10, 0.20, 0.30],
                       help='Sampling ratios to test')
    parser.add_argument('--n_images', type=int, default=100,
                       help='Number of test images')
    parser.add_argument('--noise_std', type=float, default=0.01,
                       help='Measurement noise std')
    parser.add_argument('--model_path', type=str,
                       default='models/pcam/20260803_211246/final_model.pt',
                       help='Path to trained diffusion model')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device')
    parser.add_argument('--dps_steps', type=int, default=200,
                       help='Number of DPS steps (default: 200 for DDPM)')
    parser.add_argument('--dps_guidance', type=float, default=1.0,
                       help='DPS blending weight (0=prior, 1=projection like DDS)')
    parser.add_argument('--dds_steps', type=int, default=200,
                       help='Number of DDS steps (default: 200 for DDPM)')
    parser.add_argument('--use_dpm_solver', action='store_true', default=False,
                       help='Use DPM-Solver sampler (default: False, use DDPM)')
    parser.add_argument('--no_dpm_solver', action='store_true',
                       help='Disable DPM-Solver, use DDPM instead')
    parser.add_argument('--dpm_solver_order', type=int, default=2, choices=[1, 2],
                       help='DPM-Solver order (1 or 2, default: 2)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Handle --no_dpm_solver flag
    use_dpm_solver = args.use_dpm_solver and not args.no_dpm_solver

    run_quantitative_comparison(
        data_root=args.data_root,
        output_dir=args.output_dir,
        sampling_ratios=args.ratios,
        n_images=args.n_images,
        noise_std=args.noise_std,
        device=args.device,
        model_path=args.model_path,
        dps_steps=args.dps_steps,
        dps_guidance=args.dps_guidance,
        dds_steps=args.dds_steps,
        use_dpm_solver=use_dpm_solver,
        dpm_solver_order=args.dpm_solver_order,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
