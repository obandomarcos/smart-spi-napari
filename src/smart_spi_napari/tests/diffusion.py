"""
Diffusion-based reconstruction for single-pixel imaging.

Uses a DDPM trained on MNIST as a prior, with measurement-guided
reverse diffusion for reconstruction (Diffusion Posterior Sampling).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
from pathlib import Path
from tqdm import tqdm


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal embeddings for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        dtype = time.dtype  # Match input dtype
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device, dtype=dtype) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResBlock(nn.Module):
    """Residual block with time embedding."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)

        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        # Add time embedding
        h = h + self.time_mlp(t_emb)[:, :, None, None]

        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)

        return h + self.skip(x)


class SimpleUNet(nn.Module):
    """
    Simple UNet for MNIST denoising.

    Input: (B, 1, H, W) noisy image + timestep
    Output: (B, 1, H, W) predicted noise
    """

    def __init__(self, image_size: int = 14, base_channels: int = 64, time_dim: int = 128):
        super().__init__()
        self.image_size = image_size
        self.time_dim = time_dim

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim)
        )

        # Encoder
        self.conv_in = nn.Conv2d(1, base_channels, 3, padding=1)
        self.down1 = ResBlock(base_channels, base_channels, time_dim)
        self.down2 = ResBlock(base_channels, base_channels * 2, time_dim)
        self.pool = nn.MaxPool2d(2)

        # Middle
        self.mid1 = ResBlock(base_channels * 2, base_channels * 2, time_dim)
        self.mid2 = ResBlock(base_channels * 2, base_channels * 2, time_dim)

        # Decoder
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels * 2, 2, stride=2)
        self.up_block1 = ResBlock(base_channels * 4, base_channels, time_dim)
        self.up2 = nn.ConvTranspose2d(base_channels, base_channels, 2, stride=2)
        self.up_block2 = ResBlock(base_channels * 2, base_channels, time_dim)

        # Output
        self.conv_out = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, H, W) noisy image
            t: (B,) timesteps

        Returns:
            (B, 1, H, W) predicted noise
        """
        # Time embedding
        t_emb = self.time_mlp(t)

        # Encoder
        h1 = self.conv_in(x)
        h1 = self.down1(h1, t_emb)

        h2 = self.pool(h1)
        h2 = self.down2(h2, t_emb)

        # Middle
        h = self.pool(h2)
        h = self.mid1(h, t_emb)
        h = self.mid2(h, t_emb)

        # Decoder with skip connections
        h = self.up1(h)
        # Handle size mismatch
        if h.shape != h2.shape:
            h = F.interpolate(h, size=h2.shape[2:], mode='nearest')
        h = torch.cat([h, h2], dim=1)
        h = self.up_block1(h, t_emb)

        h = self.up2(h)
        if h.shape != h1.shape:
            h = F.interpolate(h, size=h1.shape[2:], mode='nearest')
        h = torch.cat([h, h1], dim=1)
        h = self.up_block2(h, t_emb)

        return self.conv_out(h)


class DiffusionModel(nn.Module):
    """
    DDPM diffusion model for MNIST.

    Implements:
    - Forward diffusion: q(x_t | x_0)
    - Reverse diffusion: p(x_{t-1} | x_t)
    - Measurement-guided sampling for reconstruction
    """

    def __init__(
        self,
        image_size: int = 14,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu"
    ):
        super().__init__()
        self.image_size = image_size
        self.image_dim = image_size * image_size
        self.num_timesteps = num_timesteps
        self.device = device

        # Create noise schedule (ensure float32)
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # Precompute values for q(x_t | x_0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Precompute values for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

        # Create denoising network
        self.model = SimpleUNet(image_size=image_size).to(device)

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward diffusion: sample x_t given x_0.

        q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]

        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute mean and variance of p(x_{t-1} | x_t).
        """
        # Predict noise
        pred_noise = self.model(x_t, t.float())

        # Predict x_0
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        pred_x0 = (x_t - sqrt_one_minus_alpha * pred_noise) / sqrt_alpha
        pred_x0 = torch.clamp(pred_x0, -1, 1)

        # Compute posterior mean
        coef1 = self.posterior_mean_coef1[t][:, None, None, None]
        coef2 = self.posterior_mean_coef2[t][:, None, None, None]
        posterior_mean = coef1 * pred_x0 + coef2 * x_t

        # Posterior variance
        posterior_variance = self.posterior_variance[t][:, None, None, None]
        posterior_log_variance = self.posterior_log_variance_clipped[t][:, None, None, None]

        return posterior_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """Single step of reverse diffusion."""
        batch_size = x_t.shape[0]
        t_tensor = torch.full((batch_size,), t, device=self.device, dtype=torch.long)

        mean, variance, _ = self.p_mean_variance(x_t, t_tensor)

        if t == 0:
            return mean
        else:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(variance) * noise

    @torch.no_grad()
    def sample(self, batch_size: int = 1) -> torch.Tensor:
        """Generate samples using reverse diffusion."""
        x = torch.randn(batch_size, 1, self.image_size, self.image_size, device=self.device)

        for t in reversed(range(self.num_timesteps)):
            x = self.p_sample(x, t)

        return x

    def training_step(self, x_0: torch.Tensor) -> torch.Tensor:
        """
        Single training step - predict noise added to x_0.

        Args:
            x_0: (B, 1, H, W) clean images, normalized to [-1, 1]

        Returns:
            MSE loss
        """
        batch_size = x_0.shape[0]

        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)

        # Sample noise
        noise = torch.randn_like(x_0)

        # Get noisy images
        x_t = self.q_sample(x_0, t, noise)

        # Predict noise
        pred_noise = self.model(x_t, t.float())

        # MSE loss
        loss = F.mse_loss(pred_noise, noise)

        return loss

    def reconstruct_with_measurements(
        self,
        measurement_matrix: torch.Tensor,
        observations: torch.Tensor,
        num_steps: Optional[int] = None,
        guidance_scale: float = 1.0,
        sigma_y: float = 0.01
    ) -> torch.Tensor:
        """
        Measurement-guided reverse diffusion (DPS-style).

        Reconstructs image x such that y ≈ Hx using diffusion prior.

        Args:
            measurement_matrix: (M, D) measurement patterns
            observations: (M,) observed measurements
            num_steps: Number of diffusion steps (None = all)
            guidance_scale: Scale for measurement guidance gradient
            sigma_y: Measurement noise std for likelihood

        Returns:
            (D,) reconstructed image
        """
        if num_steps is None:
            num_steps = self.num_timesteps

        # Start from noise
        x = torch.randn(1, 1, self.image_size, self.image_size, device=self.device)

        # Subsample timesteps if needed
        if num_steps < self.num_timesteps:
            timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps, dtype=torch.long, device=self.device)
        else:
            timesteps = torch.arange(self.num_timesteps - 1, -1, -1, device=self.device)

        for i, t in enumerate(timesteps):
            t_int = t.item()
            t_tensor = torch.full((1,), t_int, device=self.device, dtype=torch.long)

            # Enable gradient for guidance
            x = x.detach().requires_grad_(True)

            # Get predicted x_0
            pred_noise = self.model(x, t_tensor.float())
            sqrt_alpha = self.sqrt_alphas_cumprod[t_int]
            sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t_int]
            pred_x0 = (x - sqrt_one_minus_alpha * pred_noise) / sqrt_alpha
            pred_x0 = torch.clamp(pred_x0, -1, 1)

            # Compute measurement likelihood gradient
            # Convert pred_x0 from [-1, 1] to [0, 1] to match measurement space
            pred_x0_01 = (pred_x0 + 1) / 2
            pred_x0_flat = pred_x0_01.view(-1)

            # Measurement residual
            residual = observations - measurement_matrix @ pred_x0_flat
            residual_norm = torch.sqrt((residual ** 2).sum() + 1e-8)

            # DPS loss: use L2 norm (not squared) for stability
            loss = residual_norm

            # Gradient w.r.t. x_t
            grad = torch.autograd.grad(loss, x)[0]

            # Normalize gradient for consistent step sizes
            grad_norm = torch.sqrt((grad ** 2).sum() + 1e-8)
            grad = grad / grad_norm

            # Standard reverse step
            x = x.detach()
            mean, variance, _ = self.p_mean_variance(x, t_tensor)

            # DPS guidance: subtract normalized gradient (no variance multiplication)
            mean = mean - guidance_scale * grad

            if t_int > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(variance) * noise
            else:
                x = mean

        # Convert from [-1, 1] to [0, 1] and flatten
        x = (x + 1) / 2
        x = torch.clamp(x, 0, 1)

        return x.view(-1)


class DiffusionReconstructor:
    """
    Wrapper for using diffusion model for SPI reconstruction.

    Handles training the diffusion model and using it for reconstruction.
    """

    def __init__(
        self,
        image_size: int = 14,
        num_timesteps: int = 200,
        device: str = "cpu"
    ):
        self.image_size = image_size
        self.image_dim = image_size * image_size
        self.device = device

        self.diffusion = DiffusionModel(
            image_size=image_size,
            num_timesteps=num_timesteps,
            device=device
        )

        self.is_trained = False

    def train(
        self,
        train_dataset,
        num_epochs: int = 10,
        batch_size: int = 64,
        lr: float = 1e-3
    ):
        """
        Train the diffusion model on MNIST.

        Args:
            train_dataset: Dataset returning (image, label) tuples
            num_epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
        """
        from torch.utils.data import DataLoader

        dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.diffusion.model.parameters(), lr=lr)

        self.diffusion.train()

        print(f"Training diffusion model for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
            for images, _ in pbar:
                # Reshape to (B, 1, H, W) and normalize to [-1, 1]
                images = images.view(-1, 1, self.image_size, self.image_size).to(self.device)
                images = images * 2 - 1  # [0, 1] -> [-1, 1]

                optimizer.zero_grad()
                loss = self.diffusion.training_step(images)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1
                pbar.set_postfix(loss=loss.item())

            avg_loss = epoch_loss / num_batches
            print(f"Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")

        self.is_trained = True
        print("Diffusion model training complete!")

    def reconstruct(
        self,
        measurement_matrix: torch.Tensor,
        observations: torch.Tensor,
        num_steps: int = 50,
        guidance_scale: float = 0.5
    ) -> torch.Tensor:
        """
        Reconstruct image from measurements using diffusion prior.

        Args:
            measurement_matrix: (M, D) measurement patterns
            observations: (M,) observed measurements
            num_steps: Number of diffusion steps for reconstruction
            guidance_scale: Measurement guidance strength

        Returns:
            (D,) reconstructed image
        """
        self.diffusion.eval()

        with torch.enable_grad():  # Need gradients for guidance
            return self.diffusion.reconstruct_with_measurements(
                measurement_matrix=measurement_matrix,
                observations=observations,
                num_steps=num_steps,
                guidance_scale=guidance_scale
            )

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.diffusion.model.state_dict(),
            'image_size': self.image_size,
            'num_timesteps': self.diffusion.num_timesteps,
            'is_trained': self.is_trained
        }, path)
        print(f"Diffusion model saved to {path}")

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.diffusion.model.load_state_dict(checkpoint['model_state_dict'])
        self.is_trained = checkpoint.get('is_trained', True)
        print(f"Diffusion model loaded from {path}")

    @classmethod
    def load_or_train(
        cls,
        image_size: int = 14,
        num_timesteps: int = 200,
        cache_dir: str = "./models",
        num_epochs: int = 50,
        device: str = "cpu",
        force_retrain: bool = False,
        dataset: str = "mnist"
    ):
        """
        Load a cached pretrained model or train one if not available.

        This is the recommended way to get a pretrained diffusion model.
        The model is automatically cached for future use.

        Args:
            image_size: Image size (must match training data)
            num_timesteps: Number of diffusion timesteps
            cache_dir: Directory to cache trained models
            num_epochs: Training epochs if model not cached
            device: Device to use
            force_retrain: Force retraining even if cached
            dataset: "mnist" or "cifar"

        Returns:
            DiffusionReconstructor with pretrained weights
        """
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        model_name = f"{dataset}_diffusion_size{image_size}_steps{num_timesteps}.pt"
        model_path = cache_path / model_name

        reconstructor = cls(
            image_size=image_size,
            num_timesteps=num_timesteps,
            device=device
        )

        if model_path.exists() and not force_retrain:
            print(f"Loading cached model from {model_path}")
            reconstructor.load(str(model_path))
        else:
            print(f"No cached model found. Training new model on {dataset.upper()}...")

            if dataset == "cifar":
                from .data import CIFAR10GrayscaleDataset
                train_dataset = CIFAR10GrayscaleDataset(
                    target_size=(image_size, image_size),
                    train=True,
                    device=device
                )
            else:
                from .data import MNISTDataset
                train_dataset = MNISTDataset(
                    target_size=(image_size, image_size),
                    train=True,
                    device=device
                )

            reconstructor.train(
                train_dataset,
                num_epochs=num_epochs,
                batch_size=128,
                lr=1e-3
            )

            reconstructor.save(str(model_path))
            print(f"Model cached to {model_path}")

        return reconstructor

    @classmethod
    def from_pretrained(
        cls,
        source: str = "huggingface",
        model_id: str = "google/ddpm-ema-mnist-32",
        image_size: int = 28,
        device: str = "cpu",
        cache_dir: str = "./models"
    ):
        """
        Load a pretrained diffusion model from HuggingFace or other sources.

        Args:
            source: "huggingface" or "url"
            model_id: HuggingFace model ID or URL
            image_size: Target image size (will resize if needed)
            device: Device to use
            cache_dir: Directory to cache models

        Returns:
            DiffusionReconstructor with pretrained weights

        Example:
            # From HuggingFace (requires diffusers library)
            diffusion = DiffusionReconstructor.from_pretrained(
                source="huggingface",
                model_id="google/ddpm-ema-cifar10-32",
                device="cuda"
            )
        """
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        if source == "huggingface":
            return cls._load_from_huggingface(model_id, image_size, device, cache_path)
        elif source == "url":
            return cls._load_from_url(model_id, image_size, device, cache_path)
        else:
            raise ValueError(f"Unknown source: {source}. Use 'huggingface' or 'url'")

    @classmethod
    def _load_from_huggingface(cls, model_id: str, image_size: int, device: str, cache_path: Path):
        """Load pretrained model from HuggingFace diffusers."""
        try:
            from diffusers import DDPMPipeline
            import os

            print(f"Loading pretrained model from HuggingFace: {model_id}")

            # Try loading with local_files_only first (if cached)
            try:
                pipeline = DDPMPipeline.from_pretrained(
                    model_id,
                    cache_dir=cache_path,
                    local_files_only=True
                )
                print("Loaded from local cache")
            except Exception:
                # Download if not cached
                print("Downloading model (this may take a moment)...")
                os.environ.setdefault('HF_HUB_OFFLINE', '0')
                pipeline = DDPMPipeline.from_pretrained(
                    model_id,
                    cache_dir=cache_path
                )

            pipeline = pipeline.to(device)

            # Create wrapper that uses HuggingFace model
            return HuggingFaceDiffusionWrapper(
                pipeline=pipeline,
                image_size=image_size,
                device=device
            )

        except ImportError:
            print("diffusers library not installed. Install with: pip install diffusers")
            print("Falling back to training local model...")
            return cls.load_or_train(image_size=image_size, device=device, cache_dir=str(cache_path))

        except OSError as e:
            print(f"Failed to load from HuggingFace: {e}")
            print("Falling back to training local model...")
            return cls.load_or_train(image_size=image_size, device=device, cache_dir=str(cache_path))

        except Exception as e:
            print(f"Error loading HuggingFace model: {e}")
            print("Falling back to training local model...")
            return cls.load_or_train(image_size=image_size, device=device, cache_dir=str(cache_path))

    @classmethod
    def _load_from_url(cls, url: str, image_size: int, device: str, cache_path: Path):
        """Download and load pretrained weights from URL."""
        import urllib.request
        import hashlib

        # Create filename from URL hash
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        model_path = cache_path / f"diffusion_pretrained_{url_hash}.pt"

        if not model_path.exists():
            print(f"Downloading pretrained model from {url}...")
            try:
                urllib.request.urlretrieve(url, model_path)
            except Exception as e:
                print(f"Failed to download: {e}")
                print("Falling back to training from scratch...")
                return cls.load_or_train(image_size=image_size, device=device)

        reconstructor = cls(image_size=image_size, device=device)
        reconstructor.load(str(model_path))
        return reconstructor


class HuggingFaceDiffusionWrapper:
    """
    Wrapper to use HuggingFace diffusers models for SPI reconstruction.

    This allows using pretrained models from HuggingFace Hub with
    measurement-guided reconstruction (DPS - Diffusion Posterior Sampling).
    """

    # Standard luminance weights for RGB to grayscale
    LUMINANCE_WEIGHTS = torch.tensor([0.299, 0.587, 0.114])

    def __init__(self, pipeline, image_size: int, device: str = "cpu"):
        self.pipeline = pipeline
        self.image_size = image_size
        self.image_dim = image_size * image_size
        self.device = device
        self.is_trained = True

        # Get model's native size and channels
        self.native_size = pipeline.unet.config.sample_size
        self.num_channels = pipeline.unet.config.in_channels

        # Move luminance weights to device
        self.lum_weights = self.LUMINANCE_WEIGHTS.to(device)

    def _rgb_to_grayscale(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Convert RGB image to grayscale using luminance weights.

        Args:
            rgb: (B, 3, H, W) RGB image in [-1, 1]

        Returns:
            (B, 1, H, W) grayscale image in [-1, 1]
        """
        # rgb is (B, 3, H, W), weights are (3,)
        # Result should be (B, 1, H, W)
        gray = (rgb[:, 0:1] * self.lum_weights[0] +
                rgb[:, 1:2] * self.lum_weights[1] +
                rgb[:, 2:3] * self.lum_weights[2])
        return gray

    def _project_to_measurements(
        self,
        x: torch.Tensor,
        measurement_matrix: torch.Tensor,
        observations: torch.Tensor,
        reg_lambda: float = 1e-4
    ) -> torch.Tensor:
        """
        Project x onto measurement-consistent subspace.

        Uses range-null space decomposition:
        x_projected = x + H^T (H H^T + λI)^{-1} (y - H x)

        This keeps the null-space component from x (diffusion prior)
        while replacing the range-space component to match measurements.

        Args:
            x: (D,) current estimate
            measurement_matrix: (M, D) measurement matrix H
            observations: (M,) observed measurements y
            reg_lambda: Regularization parameter

        Returns:
            (D,) projected image that satisfies y ≈ Hx
        """
        # Compute residual: r = y - Hx
        residual = observations - measurement_matrix @ x

        # Compute correction: H^T (H H^T + λI)^{-1} r
        M = measurement_matrix.shape[0]
        HHT = measurement_matrix @ measurement_matrix.T
        HHT_reg = HHT + reg_lambda * torch.eye(M, device=self.device)
        z = torch.linalg.solve(HHT_reg, residual)
        correction = measurement_matrix.T @ z

        return x + correction

    def reconstruct(
        self,
        measurement_matrix: torch.Tensor,
        observations: torch.Tensor,
        num_steps: int = 50,
        guidance_scale: float = 1.0,
        verbose: bool = False
    ) -> torch.Tensor:
        """
        Reconstruct image using HuggingFace diffusion model with data consistency.

        Uses range-null space decomposition at each step:
        - Diffusion prior provides the null-space component (details not in measurements)
        - Measurements provide the range-space component (what we observed)

        Args:
            measurement_matrix: (M, image_dim) measurement patterns for grayscale
            observations: (M,) observed measurements
            num_steps: Number of diffusion steps
            guidance_scale: How strongly to enforce measurements (0=none, 1=full)
            verbose: Whether to show progress bar

        Returns:
            (image_dim,) reconstructed grayscale image in [0, 1]
        """
        # Start from random noise at native resolution
        x = torch.randn(1, self.num_channels, self.native_size, self.native_size, device=self.device)

        # Setup scheduler
        scheduler = self.pipeline.scheduler
        scheduler.set_timesteps(num_steps)

        timesteps = tqdm(scheduler.timesteps, desc="DPS sampling", leave=False) if verbose else scheduler.timesteps
        for t in timesteps:
            with torch.no_grad():
                # Standard DDPM reverse step
                noise_pred = self.pipeline.unet(x, t).sample
                step_output = scheduler.step(noise_pred, t, x)
                x = step_output.prev_sample

                # Compute predicted x0 (denoised estimate)
                alpha_prod_t = scheduler.alphas_cumprod[t]
                sqrt_alpha = torch.sqrt(alpha_prod_t)
                sqrt_one_minus_alpha = torch.sqrt(1 - alpha_prod_t)
                pred_x0 = (x - sqrt_one_minus_alpha * noise_pred) / sqrt_alpha
                pred_x0 = torch.clamp(pred_x0, -1, 1)

                # Resize to target size if needed
                if self.native_size != self.image_size:
                    pred_x0_resized = F.interpolate(
                        pred_x0, size=(self.image_size, self.image_size),
                        mode='bilinear', align_corners=False
                    )
                else:
                    pred_x0_resized = pred_x0

                # Convert to grayscale
                if self.num_channels == 3:
                    pred_gray = self._rgb_to_grayscale(pred_x0_resized)
                else:
                    pred_gray = pred_x0_resized

                # Convert to [0, 1] and flatten
                pred_gray_flat = (pred_gray.squeeze() + 1) / 2
                pred_gray_flat = pred_gray_flat.view(-1)

                # Project onto measurement-consistent subspace
                # This keeps diffusion's null-space while matching measurements
                projected = self._project_to_measurements(
                    pred_gray_flat, measurement_matrix, observations
                )
                projected = torch.clamp(projected, 0, 1)

                # Blend between diffusion and projected based on guidance_scale
                corrected = (1 - guidance_scale) * pred_gray_flat + guidance_scale * projected

                # Convert back to [-1, 1]
                corrected_norm = corrected * 2 - 1
                corrected_img = corrected_norm.view(self.image_size, self.image_size)

                # For grayscale model, update x with corrected estimate
                if self.num_channels == 1:
                    if self.native_size != self.image_size:
                        corrected_full = F.interpolate(
                            corrected_img.unsqueeze(0).unsqueeze(0),
                            size=(self.native_size, self.native_size),
                            mode='bilinear', align_corners=False
                        )
                    else:
                        corrected_full = corrected_img.unsqueeze(0).unsqueeze(0)

                    # Re-noise corrected x0 to current timestep for next iteration
                    x = sqrt_alpha * corrected_full + sqrt_one_minus_alpha * torch.randn_like(corrected_full)

        # Final output: use the last corrected estimate directly
        return corrected.view(-1)

    def save(self, path: str):
        """Save is not supported for HuggingFace wrapper."""
        print("Note: HuggingFace models are cached automatically.")

    def load(self, path: str):
        """Load is not supported for HuggingFace wrapper."""
        raise NotImplementedError("Use from_pretrained() to load HuggingFace models")
