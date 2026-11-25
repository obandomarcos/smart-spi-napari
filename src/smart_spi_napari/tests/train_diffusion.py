"""
Training script for PatchCamelyon diffusion model.

Usage:
    python -m oap.pcam.train_diffusion --epochs 100 --device cuda

    # Quick test with limited samples
    python -m oap.pcam.train_diffusion --epochs 5 --max_samples 1000 --device cuda
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from .data import PatchCamelyonDataset
from ..processors.diffusion_pcam import DiffusionModelPCam, EMA


def train(
    num_epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    num_timesteps: int = 1000,
    max_samples: int = None,
    checkpoint_dir: str = 'models/pcam',
    data_root: str = 'data/pcam',
    device: str = 'cuda',
    save_every: int = 10,
    sample_every: int = 20,
    seed: int = 42,
    model_size: str = 'base'
):
    """
    Train DDPM on PatchCamelyon.

    Args:
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        weight_decay: AdamW weight decay
        num_timesteps: Diffusion timesteps
        max_samples: Limit training samples (None = all)
        checkpoint_dir: Directory to save checkpoints
        data_root: Directory containing PatchCamelyon data
        device: Torch device
        save_every: Save checkpoint every N epochs
        sample_every: Generate samples every N epochs
        seed: Random seed
        model_size: Model size - 'base' (~60M params) or 'large' (~240M params)
    """
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create checkpoint directory
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = checkpoint_path / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("PatchCamelyon Diffusion Model Training")
    print(f"{'='*60}")
    print(f"Model size: {model_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Timesteps: {num_timesteps}")
    print(f"Device: {device}")
    print(f"Output: {run_dir}")
    print(f"{'='*60}\n")

    # Load dataset
    print("Loading PatchCamelyon dataset...")
    train_dataset = PatchCamelyonDataset(
        split='train',
        root=data_root,
        max_samples=max_samples,
        cache_in_memory=True,
        device='cpu'  # Load to CPU, batch to GPU
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Create model
    print(f"\nInitializing diffusion model (size={model_size})...")
    model = DiffusionModelPCam(
        image_size=128,
        num_timesteps=num_timesteps,
        device=device,
        model_size=model_size
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,} ({num_params/1e6:.1f}M)")

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Learning rate scheduler (cosine annealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=learning_rate / 10
    )

    # EMA for smoother samples
    ema = EMA(model.model, decay=0.9999)
    print("EMA initialized (decay=0.9999)")

    # Training history
    history = {
        'loss': [],
        'epoch_loss': [],
        'lr': []
    }

    # Save config
    config = {
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'num_timesteps': num_timesteps,
        'image_size': 128,
        'model_size': model_size,
        'max_samples': max_samples,
        'num_params': num_params,
        'timestamp': timestamp
    }
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Training loop
    print("\nStarting training...")
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, (images, _) in enumerate(pbar):
            # Move to device and add channel dimension
            images = images.to(device)
            if images.dim() == 3:
                images = images.unsqueeze(1)

            # Training step
            optimizer.zero_grad()
            loss = model.training_step(images)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # Update EMA
            ema.update(model.model)

            # Record loss
            loss_val = loss.item()
            epoch_losses.append(loss_val)
            history['loss'].append(loss_val)

            pbar.set_postfix({
                'loss': f'{loss_val:.4f}',
                'avg': f'{np.mean(epoch_losses):.4f}'
            })

        # End of epoch
        avg_epoch_loss = np.mean(epoch_losses)
        history['epoch_loss'].append(avg_epoch_loss)
        history['lr'].append(scheduler.get_last_lr()[0])

        scheduler.step()

        print(f"Epoch {epoch+1}: avg_loss={avg_epoch_loss:.4f}, lr={scheduler.get_last_lr()[0]:.2e}")

        # Save checkpoint
        if (epoch + 1) % save_every == 0 or avg_epoch_loss < best_loss:
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.model.state_dict(),
                'ema_state_dict': ema.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_epoch_loss,
                'image_size': 128,
                'num_timesteps': num_timesteps,
                'model_size': model_size,
                'config': config
            }

            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                torch.save(checkpoint, run_dir / 'best_model.pt')
                print(f"  -> Saved best model (loss={best_loss:.4f}) with EMA")

            torch.save(checkpoint, run_dir / f'checkpoint_epoch{epoch+1}.pt')

        # Generate samples
        if (epoch + 1) % sample_every == 0:
            print("  -> Generating samples...")
            model.eval()
            with torch.no_grad():
                samples = model.sample(batch_size=4, show_progress=False)
                samples = samples.cpu().numpy()

            # Plot samples
            fig, axes = plt.subplots(1, 4, figsize=(12, 3))
            for i, ax in enumerate(axes):
                ax.imshow(samples[i, 0], cmap='gray', vmin=0, vmax=1)
                ax.axis('off')
            plt.suptitle(f'Epoch {epoch+1} Samples')
            plt.tight_layout()
            plt.savefig(run_dir / f'samples_epoch{epoch+1}.png', dpi=150)
            plt.close()
            print(f"  -> Saved samples to {run_dir / f'samples_epoch{epoch+1}.png'}")

    # Final save with EMA
    model.save(str(run_dir / 'final_model.pt'), ema=ema)

    # Save training history
    with open(run_dir / 'history.json', 'w') as f:
        json.dump(history, f)

    # Plot training curve
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history['epoch_loss'])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss per Epoch')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history['lr'])
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(run_dir / 'training_curves.png', dpi=150)
    plt.close()

    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Results saved to: {run_dir}")
    print(f"{'='*60}")

    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train PatchCamelyon Diffusion Model')

    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--timesteps', type=int, default=1000,
                        help='Number of diffusion timesteps')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Limit training samples (for testing)')
    parser.add_argument('--checkpoint_dir', type=str, default='models/pcam',
                        help='Directory for checkpoints')
    parser.add_argument('--data_root', type=str, default='data/pcam',
                        help='Directory containing PatchCamelyon data')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--sample_every', type=int, default=20,
                        help='Generate samples every N epochs')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--model_size', type=str, default='base',
                        choices=['base', 'large'],
                        help='Model size: base (~60M params) or large (~240M params)')

    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    train(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_timesteps=args.timesteps,
        max_samples=args.max_samples,
        checkpoint_dir=args.checkpoint_dir,
        data_root=args.data_root,
        device=args.device,
        save_every=args.save_every,
        sample_every=args.sample_every,
        seed=args.seed,
        model_size=args.model_size
    )


if __name__ == '__main__':
    main()
