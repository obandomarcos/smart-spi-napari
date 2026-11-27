"""
DDPM diffusion model for grayscale images (the PCam prior, 64/128 px).

The MNIST prior uses a smaller UNet: see diffusion_mnist.py.

Implements a UNet-based denoising diffusion probabilistic model (DDPM)
for learning the score function of images. Supports both 64x64 and 128x128.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
from pathlib import Path


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal embeddings for diffusion timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResBlock(nn.Module):
    """Residual block with time embedding and optional attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_dim: int,
        num_groups: int = 32,
        dropout: float = 0.1
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)

        # Use min of num_groups and channels for GroupNorm
        self.norm1 = nn.GroupNorm(min(num_groups, out_ch), out_ch)
        self.norm2 = nn.GroupNorm(min(num_groups, out_ch), out_ch)

        self.dropout = nn.Dropout(dropout)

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

        h = self.dropout(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)

        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Self-attention layer for spatial features."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(min(32, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)

        qkv = self.qkv(h)
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, heads, HW, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # (B, heads, HW, head_dim)
        out = out.permute(0, 1, 3, 2)  # (B, heads, head_dim, HW)
        out = out.reshape(B, C, H, W)

        return x + self.proj(out)


class Downsample(nn.Module):
    """Downsample by factor of 2."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Upsample by factor of 2."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet for grayscale image denoising.

    Supports arbitrary image sizes (must be divisible by 2^num_resolutions).
    """

    def __init__(
        self,
        image_size: int = 128,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8, 8),
        time_dim: int = 256,
        num_res_blocks: int = 2,
        attn_resolutions: Tuple[int, ...] = (16, 8),
        dropout: float = 0.1,
        num_groups: int = 32
    ):
        super().__init__()

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.time_dim = time_dim
        self.image_size = image_size

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )

        # Channel sizes at each resolution
        channels = [base_channels * m for m in channel_mults]
        num_resolutions = len(channel_mults)

        # Input convolution
        self.conv_in = nn.Conv2d(in_channels, channels[0], 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        resolution = image_size
        for i in range(num_resolutions):
            in_ch = channels[i - 1] if i > 0 else channels[0]
            out_ch = channels[i]

            block = nn.ModuleList()
            for _ in range(num_res_blocks):
                block.append(ResBlock(in_ch, out_ch, time_dim, num_groups, dropout))
                in_ch = out_ch

                # Add attention at specified resolutions
                if resolution in attn_resolutions:
                    block.append(SelfAttention(out_ch))

            self.down_blocks.append(block)

            # Downsample (except at last resolution)
            if i < num_resolutions - 1:
                self.down_samples.append(Downsample(out_ch))
                resolution //= 2
            else:
                self.down_samples.append(nn.Identity())

        # Middle
        mid_ch = channels[-1]
        self.mid_block1 = ResBlock(mid_ch, mid_ch, time_dim, num_groups, dropout)
        self.mid_attn = SelfAttention(mid_ch)
        self.mid_block2 = ResBlock(mid_ch, mid_ch, time_dim, num_groups, dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for i in reversed(range(num_resolutions)):
            out_ch = channels[i]
            in_ch = channels[i + 1] if i < num_resolutions - 1 else channels[-1]

            # Upsample (except at first decoder level)
            if i < num_resolutions - 1:
                self.up_samples.append(Upsample(in_ch))
                resolution *= 2
            else:
                self.up_samples.append(nn.Identity())

            block = nn.ModuleList()
            for j in range(num_res_blocks + 1):  # +1 for skip connection
                # Account for skip connection
                skip_ch = channels[i] if j == 0 else 0
                block_in_ch = in_ch + skip_ch if j == 0 else out_ch

                block.append(ResBlock(block_in_ch, out_ch, time_dim, num_groups, dropout))

                if resolution in attn_resolutions:
                    block.append(SelfAttention(out_ch))

                in_ch = out_ch

            self.up_blocks.append(block)

        # Output
        self.conv_out = nn.Sequential(
            nn.GroupNorm(min(num_groups, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], in_channels, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, 1, H, W) noisy image
            t: (B,) timesteps

        Returns:
            (B, 1, H, W) predicted noise
        """
        # Time embedding
        t_emb = self.time_mlp(t)

        # Input conv
        h = self.conv_in(x)

        # Encoder with skip connections
        skips = []
        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, t_emb)
                else:
                    h = block(h)
            skips.append(h)
            h = downsample(h)

        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Decoder with skip connections
        for blocks, upsample in zip(self.up_blocks, self.up_samples):
            h = upsample(h)

            # Concatenate skip connection
            skip = skips.pop()
            if h.shape != skip.shape:
                h = F.interpolate(h, size=skip.shape[2:], mode='nearest')
            h = torch.cat([h, skip], dim=1)

            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, t_emb)
                else:
                    h = block(h)

        return self.conv_out(h)


class DiffusionModel(nn.Module):
    """
    DDPM Diffusion Model.

    Implements:
    - Forward diffusion: q(x_t | x_0)
    - Reverse diffusion: p(x_{t-1} | x_t)
    - Training with noise prediction loss
    """

    def __init__(
        self,
        image_size: int = 128,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cuda",
        base_channels: int = 64,
        attn_resolutions: Tuple[int, ...] = (16, 8)
    ):
        super().__init__()

        self.image_size = image_size
        self.image_dim = image_size * image_size
        self.num_timesteps = num_timesteps
        self.device = device

        # Create noise schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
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
        self.model = UNet(
            image_size=image_size,
            in_channels=1,
            base_channels=base_channels,
            attn_resolutions=attn_resolutions
        ).to(device)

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
        """Compute mean and variance of p(x_{t-1} | x_t)."""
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
    def sample(self, batch_size: int = 1, show_progress: bool = True) -> torch.Tensor:
        """Generate samples using reverse diffusion."""
        from tqdm import tqdm

        x = torch.randn(batch_size, 1, self.image_size, self.image_size, device=self.device)

        timesteps = reversed(range(self.num_timesteps))
        if show_progress:
            timesteps = tqdm(timesteps, desc="Sampling", total=self.num_timesteps)

        for t in timesteps:
            x = self.p_sample(x, t)

        # Convert from [-1, 1] to [0, 1]
        x = (x + 1) / 2
        x = torch.clamp(x, 0, 1)

        return x

    def training_step(self, x_0: torch.Tensor) -> torch.Tensor:
        """
        Single training step - predict noise added to x_0.

        Args:
            x_0: (B, 1, H, W) or (B, H, W) clean images, normalized to [0, 1]

        Returns:
            MSE loss
        """
        # Ensure correct shape
        if x_0.dim() == 3:
            x_0 = x_0.unsqueeze(1)

        batch_size = x_0.shape[0]

        # Convert from [0, 1] to [-1, 1]
        x_0 = x_0 * 2 - 1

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

    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'image_size': self.image_size,
            'num_timesteps': self.num_timesteps,
        }
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        # Handle different checkpoint formats
        if 'ema_state_dict' in checkpoint:
            # Load EMA weights if available
            ema_state = checkpoint['ema_state_dict']
            shadow = ema_state.get('shadow', {})
            state_dict = self.model.state_dict()
            for name in shadow:
                if name in state_dict:
                    state_dict[name] = shadow[name].to(self.device)
            self.model.load_state_dict(state_dict)
            print(f"Model loaded from {path} (using EMA weights)")
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Model loaded from {path}")

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        device: str = "cuda"
    ) -> "DiffusionModel":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        # Try to get parameters from top-level, then config, then default
        config = checkpoint.get('config', {})
        image_size = checkpoint.get('image_size') or config.get('image_size', 128)
        num_timesteps = checkpoint.get('num_timesteps') or config.get('num_timesteps', 1000)

        # Determine base_channels and attn_resolutions based on image_size
        if image_size <= 64:
            base_channels = 64
            attn_resolutions = (8, 4)
        else:
            base_channels = 64
            attn_resolutions = (16, 8)

        model = cls(
            image_size=image_size,
            num_timesteps=num_timesteps,
            device=device,
            base_channels=base_channels,
            attn_resolutions=attn_resolutions
        )

        # Handle different checkpoint formats
        if 'ema_state_dict' in checkpoint:
            ema_state = checkpoint['ema_state_dict']
            shadow = ema_state.get('shadow', {})
            state_dict = model.model.state_dict()
            for name in shadow:
                if name in state_dict:
                    state_dict[name] = shadow[name].to(device)
            model.model.load_state_dict(state_dict)
            print(f"Loaded EMA weights from {path}")
        else:
            model.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded weights from {path}")

        return model


#: Name used by the comparison scripts in tests/.
DiffusionModelPCam = DiffusionModel
