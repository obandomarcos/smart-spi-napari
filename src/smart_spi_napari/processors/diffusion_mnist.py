"""
DDPM diffusion model for the MNIST prior (32 px).

Small UNet (two resolution levels, max-pool down, transposed-conv up), the
architecture of ``weights/mnist_diffusion_size32_steps200.pt``. The PCam prior
uses a larger UNet: see diffusion_pcam.py. Images are in [-1, 1] and the model
predicts the noise, like the PCam one, so the samplers treat both the same.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SinusoidalPositionEmbeddings",
    "ResBlock",
    "SimpleUNet",
    "MNISTDiffusion",
    "is_mnist_state_dict",
]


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


def is_mnist_state_dict(state_dict):
    """True if ``state_dict`` belongs to :class:`SimpleUNet`."""
    return "down1.conv1.weight" in state_dict and "up_block1.conv1.weight" in state_dict


class MNISTDiffusion(nn.Module):
    """
    Noise schedule + :class:`SimpleUNet`, with the attributes the DPS/DDS
    samplers use (``image_size``, ``num_timesteps``, ``sqrt_alphas_cumprod``,
    ``sqrt_one_minus_alphas_cumprod``, ``model``).
    """

    def __init__(
        self,
        image_size=32,
        num_timesteps=200,
        beta_start=1e-4,
        beta_end=0.02,
        device="cpu",
        base_channels=64,
        time_dim=128,
    ):
        super().__init__()
        self.image_size = image_size
        self.num_timesteps = num_timesteps
        self.device = device

        self.betas = torch.linspace(
            beta_start, beta_end, num_timesteps, device=device, dtype=torch.float32
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.model = SimpleUNet(
            image_size=image_size, base_channels=base_channels, time_dim=time_dim
        ).to(device)

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cpu"):
        """Build from a checkpoint path or an already loaded checkpoint dict."""
        if not isinstance(checkpoint, dict):
            checkpoint = torch.load(checkpoint, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        else:
            state = checkpoint["ema_state_dict"]["shadow"]
        config = checkpoint.get("config", {}) or {}
        model = cls(
            image_size=checkpoint.get("image_size") or config.get("image_size", 32),
            num_timesteps=checkpoint.get("num_timesteps") or config.get("num_timesteps", 200),
            device=device,
            base_channels=state["conv_in.weight"].shape[0],
            time_dim=state["time_mlp.3.weight"].shape[0],
        )
        model.model.load_state_dict({k: v.to(device) for k, v in state.items()})
        return model
