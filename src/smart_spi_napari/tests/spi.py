"""
Single-Pixel Imaging (SPI) measurement operators for 128x128 images.

Implements measurement models: y = A @ x + noise
where A is the Hadamard measurement matrix and x is the flattened image.

Default image size is 128x128 = 16384 dimensions (power of 2).
"""

import torch
import numpy as np
from scipy.linalg import hadamard
from typing import Optional, Union


class HadamardSPI:
    """
    Hadamard measurement operator for Single-Pixel Imaging.

    For 128x128 images, the Hadamard matrix is 16384x16384 (~1GB in float32).
    This implementation stores it on CPU and transfers rows to GPU as needed.
    """

    def __init__(
        self,
        image_size: int = 128,
        device: str = 'cuda',
        normalize: bool = True
    ):
        """
        Initialize Hadamard SPI operator.

        Args:
            image_size: Image size (must give power-of-2 when squared)
            device: Torch device for computations
            normalize: Whether to normalize Hadamard matrix rows
        """
        self.image_size = image_size
        self.image_dim = image_size * image_size  # 16384 for 128x128
        self.device = device
        self.normalize = normalize
        self.n_patterns = self.image_dim

        # Verify power of 2
        if self.image_dim & (self.image_dim - 1) != 0:
            raise ValueError(
                f"image_size^2 = {self.image_dim} must be a power of 2. "
                f"Use image_size = 64, 128, 256, etc."
            )

        print(f"Generating {self.image_dim}x{self.image_dim} Hadamard matrix...")

        # Generate Hadamard matrix on CPU
        H_np = hadamard(self.image_dim).astype(np.float32)

        if normalize:
            H_np = H_np / np.sqrt(self.image_dim)

        self.H_cpu = torch.from_numpy(H_np)
        print(f"Hadamard matrix ready: {self.H_cpu.shape} ({self.H_cpu.element_size() * self.H_cpu.numel() / 1e6:.1f} MB)")

        # Compute sequency order (number of sign changes per row)
        self.sequency_order = self._compute_sequency_order()

    def _compute_sequency_order(self) -> torch.Tensor:
        """
        Compute 2D sequency ordering for flattened Hadamard patterns.

        Each row of self.H_cpu is reshaped into an
        (image_size, image_size) spatial pattern.

        The ordering score is the total number of horizontal and
        vertical sign changes. Ties preserve the original row order.

        Returns:
            (n_patterns,) CPU indices sorted by ascending score.
        """
        # Process patterns in batches to avoid large temporary tensors.
        batch_size = 256
        n_patterns = self.H_cpu.shape[0]
        print("Holaaaaa")
        scores = torch.empty(
            n_patterns,
            dtype=torch.int64,
            device=self.H_cpu.device,
        )

        for start in range(0, n_patterns, batch_size):
            end = min(start + batch_size, n_patterns)

            patterns = (self.H_cpu[start:end] > 0).reshape(
                end - start,
                self.image_size,
                self.image_size,
            )

            horizontal_changes = (
                patterns[:, :, 1:] != patterns[:, :, :-1]
            ).sum(dim=(1, 2))

            vertical_changes = (
                patterns[:, 1:, :] != patterns[:, :-1, :]
            ).sum(dim=(1, 2))

            scores[start:end] = horizontal_changes + vertical_changes

        return torch.argsort(scores, stable=True)

    def get_sequency_indices(self, num_measurements: int) -> torch.Tensor:
        """
        Get the first num_measurements indices in sequency order.

        Sequency ordering selects patterns from low to high frequency,
        similar to taking low-frequency DCT/Fourier coefficients first.

        Args:
            num_measurements: Number of patterns to select

        Returns:
            (num_measurements,) indices in sequency order
        """
        return self.sequency_order[:num_measurements].to(self.device)

    def get_patterns(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Get Hadamard patterns for given indices.

        Args:
            indices: (M,) pattern indices (must be < n_patterns)

        Returns:
            (M, image_dim) measurement patterns (float32)
        """
        indices_cpu = indices.cpu()
        patterns = self.H_cpu[indices_cpu]
        return patterns.to(device=self.device, dtype=torch.float32)

    def measure(
        self,
        image: torch.Tensor,
        indices: torch.Tensor,
        sigma: float = 0.0
    ) -> torch.Tensor:
        """
        Take measurements of an image using selected Hadamard patterns.

        Args:
            image: (n_patterns,) or (H, W) flattened or 2D image
            indices: (M,) pattern indices to use
            sigma: Measurement noise std

        Returns:
            (M,) measurements
        """
        # Flatten image if needed
        if image.dim() == 2:
            image = image.flatten()

        # Get measurement patterns
        patterns = self.get_patterns(indices)

        # Compute measurements: y = H[indices] @ x
        measurements = patterns @ image.to(self.device)

        # Add noise
        if sigma > 0:
            noise = torch.randn_like(measurements) * sigma
            measurements = measurements + noise

        return measurements

    def get_measurement_matrix(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Get the measurement matrix for given pattern indices.

        Args:
            indices: (M,) pattern indices

        Returns:
            (M, n_patterns) measurement matrix
        """
        return self.get_patterns(indices)

    def reconstruct_ridge(
        self,
        measurements: torch.Tensor,
        indices: torch.Tensor,
        reg_lambda: float = 1e-4
    ) -> torch.Tensor:
        """
        Ridge regression reconstruction from measurements.

        Computes: x_hat = H[indices]^T (H[indices] H[indices]^T + λI)^{-1} y

        Args:
            measurements: (M,) observed measurements
            indices: (M,) pattern indices used
            reg_lambda: Regularization parameter

        Returns:
            (n_patterns,) reconstructed image
        """
        H_sub = self.get_patterns(indices)  # (M, D)
        M = H_sub.shape[0]

        # Compute (H H^T + λI)^{-1} y
        HHT = H_sub @ H_sub.T  # (M, M)
        HHT_reg = HHT + reg_lambda * torch.eye(M, device=self.device)
        z = torch.linalg.solve(HHT_reg, measurements)

        # Compute H^T z
        reconstruction = H_sub.T @ z

        return reconstruction

    def project_to_measurements(
        self,
        x: torch.Tensor,
        measurements: torch.Tensor,
        indices: torch.Tensor,
        reg_lambda: float = 1e-4
    ) -> torch.Tensor:
        """
        Project x onto measurement-consistent subspace.

        Uses range-null space decomposition:
        x_projected = x + H^T (H H^T + λI)^{-1} (y - H x)

        This keeps the null-space component from x (diffusion prior)
        while replacing the range-space component to match measurements.

        Args:
            x: (n_patterns,) current estimate
            measurements: (M,) observed measurements
            indices: (M,) pattern indices used
            reg_lambda: Regularization parameter

        Returns:
            (n_patterns,) projected image
        """
        H_sub = self.get_patterns(indices)  # (M, D)
        M = H_sub.shape[0]

        # Compute residual: r = y - Hx
        residual = measurements - H_sub @ x

        # Compute correction: H^T (H H^T + λI)^{-1} r
        HHT = H_sub @ H_sub.T
        HHT_reg = HHT + reg_lambda * torch.eye(M, device=self.device)
        z = torch.linalg.solve(HHT_reg, residual)
        correction = H_sub.T @ z

        return x + correction

    def compute_psnr(
        self,
        reconstruction: torch.Tensor,
        ground_truth: torch.Tensor,
        data_range: float = 1.0
    ) -> float:
        """
        Compute PSNR between reconstruction and ground truth.

        Args:
            reconstruction: (n_patterns,) or (H, W) reconstructed image
            ground_truth: (n_patterns,) or (H, W) ground truth image
            data_range: Dynamic range of the images

        Returns:
            PSNR in dB
        """
        reconstruction = reconstruction.flatten()
        ground_truth = ground_truth.flatten()

        mse = torch.mean((reconstruction - ground_truth) ** 2)
        if mse == 0:
            return float('inf')

        psnr = 10 * torch.log10(data_range ** 2 / mse)
        return psnr.item()


class FastHadamardSPI:
    """
    Fast Hadamard SPI using Walsh-Hadamard Transform.

    Uses O(n log n) transform instead of storing full O(n²) matrix.
    More memory efficient but requires full transform computation.
    """

    def __init__(self, image_size: int = 96, device: str = 'cuda'):
        self.image_size = image_size
        self.n_patterns = image_size * image_size
        self.device = device

        # Verify n_patterns is power of 2 (required for fast WHT)
        if not (self.n_patterns & (self.n_patterns - 1) == 0):
            raise ValueError(
                f"Image dimension {self.n_patterns} must be a power of 2 for fast WHT. "
                f"Use HadamardSPI instead."
            )

    def _walsh_hadamard_transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fast Walsh-Hadamard Transform.

        Args:
            x: (n,) input vector

        Returns:
            (n,) transformed vector
        """
        n = x.shape[0]
        h = 1

        while h < n:
            for i in range(0, n, h * 2):
                for j in range(i, i + h):
                    u = x[j]
                    v = x[j + h]
                    x[j] = u + v
                    x[j + h] = u - v
            h *= 2

        return x / np.sqrt(n)

    def measure(
        self,
        image: torch.Tensor,
        indices: torch.Tensor,
        sigma: float = 0.0
    ) -> torch.Tensor:
        """
        Measure using fast WHT and index selection.

        Note: This computes full transform then selects indices.
        Only efficient if using many patterns.
        """
        if image.dim() == 2:
            image = image.flatten()

        # Full WHT
        coeffs = self._walsh_hadamard_transform(image.clone())

        # Select measurements
        measurements = coeffs[indices]

        if sigma > 0:
            noise = torch.randn_like(measurements) * sigma
            measurements = measurements + noise

        return measurements
