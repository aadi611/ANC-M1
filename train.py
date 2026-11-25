
"""
UNetANC - Audio Noise Cancellation Training Pipeline

Features:
    - Reproducible training
    - Mixed precision (CUDA)
    - AdamW optimizer
    - Gradient clipping
    - ReduceLROnPlateau scheduler
    - Early stopping
    - Best and latest checkpoints
    - Training history visualization
"""

import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import UNetANC
from dataset import AudioDataset


# =========================================================
# CONFIGURATION
# =========================================================

class Config:
    """Centralized training configuration."""

    # Dataset paths
    CLEAN_DIR = Path(
        r"C:\mp train\dataset\clean_testset_final"
    )

    NOISY_DIR = Path(
        r"C:\mp train\dataset\pnoisy_trainset_28spk_wav"
    )

    # Dataset settings
    SAMPLE_RATE = 16_000
    TARGET_LENGTH = 32_000
    MAX_SAMPLES: Optional[int] = 1000

    # Model settings
    INPUT_CHANNELS = 1
    BASE_CHANNELS = 64
    DROPOUT = 0.2

    # Training settings
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5

    TRAIN_SPLIT = 0.8
    RANDOM_SEED = 42

    # Optimization
    GRADIENT_CLIP = 1.0
    USE_AMP = True

    # Learning rate scheduler
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 3
    MIN_LR = 1e-6

    # Early stopping
    EARLY_STOPPING_PATIENCE = 7
    MIN_DELTA = 1e-4

    # DataLoader
    NUM_WORKERS = 4

    # Output paths
    OUTPUT_DIR = Path("outputs")
    CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
    LAST_MODEL_PATH = CHECKPOINT_DIR / "last_model.pth"

    LOSS_PLOT_PATH = OUTPUT_DIR / "training_progress.png"

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(seed: int = Config.RANDOM_SEED) -> None:
    """Set random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Initialize random seeds for DataLoader workers."""

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =========================================================
# EARLY STOPPING
# =========================================================

class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
    ) -> None:

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss: float) -> Tuple[bool, bool]:
        """
        Returns:
            improved: Whether validation loss improved.
            should_stop: Whether training should stop.
        """

        improved = val_loss < self.best_loss - self.min_delta

        if improved:

            self.best_loss = val_loss
            self.counter = 0

            print(
                f"Validation loss improved: {val_loss:.6f}"
            )

        else:

            self.counter += 1

            print(
                f"Early stopping: "
                f"{self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:
                self.early_stop = True
                print("Early stopping triggered.")

        return improved, self.early_stop


# =========================================================
# CHECKPOINT MANAGEMENT
# =========================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    train_loss: float,
    val_loss: float,
    filepath: Path,
    history: Dict[str, List[float]],
) -> None:
    """Save complete training state."""

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "history": history,
        "model_config": {
            "in_channels": Config.INPUT_CHANNELS,
            "base_channels": Config.BASE_CHANNELS,
            "dropout": Config.DROPOUT,
        },
    }

    # Save atomically to avoid partially written checkpoints.
    temporary_path = filepath.with_name(
        filepath.name + ".tmp"
    )

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(filepath)

    print(f"Checkpoint saved: {filepath}")


# =========================================================
# LOSS VISUALIZATION
# =========================================================

def plot_losses(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Path = Config.LOSS_PLOT_PATH,
) -> None:
    """Plot training and validation loss."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    try:
        epochs = range(1, len(train_losses) + 1)

        ax.plot(
            epochs,
            train_losses,
            label="Training Loss",
            linewidth=2,
        )

        ax.plot(
            epochs,
            val_losses,
            label="Validation Loss",
            linewidth=2,
        )

        ax.set_title("UNetANC Training Progress")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)


# =========================================================
# TRAINING EPOCH
# =========================================================

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
) -> float:
    """Execute one complete training epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    use_amp = Config.USE_AMP and device.type == "cuda"

    for batch_idx, (noisy, clean) in enumerate(loader):

        noisy = noisy.to(
            device,
            non_blocking=True,
        )

        clean = clean.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):

            output = model(noisy)
            loss = criterion(output, clean)

        # Backward pass
        scaler.scale(loss).backward()

        # Unscale before gradient clipping.
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=Config.GRADIENT_CLIP,
        )

        scaler.step(optimizer)
        scaler.update()

        batch_samples = noisy.size(0)

        total_loss += loss.item() * batch_samples
        total_samples += batch_samples

        if batch_idx % 50 == 0:

            print(
                f"Epoch [{epoch}] "
                f"Batch [{batch_idx + 1}/{len(loader)}] "
                f"Loss: {loss.item():.6f}"
            )

    if total_samples == 0:
        raise RuntimeError("Training DataLoader is empty.")

    return total_loss / total_samples


# =========================================================
# VALIDATION
# =========================================================

def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate model on the validation dataset."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():

        for noisy, clean in loader:

            noisy = noisy.to(
                device,
                non_blocking=True,
            )

            clean = clean.to(
                device,
                non_blocking=True,
            )

            output = model(noisy)

            loss = criterion(output, clean)

            batch_samples = noisy.size(0)

            total_loss += loss.item() * batch_samples
            total_samples += batch_samples

    if total_samples == 0:
        raise RuntimeError("Validation DataLoader is empty.")

    return total_loss / total_samples


# =========================================================
# TRAINING LOOP
# =========================================================

def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    device: torch.device,
) -> Tuple[List[float], List[float]]:

    """Run complete model training with validation."""

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=Config.SCHEDULER_FACTOR,
        patience=Config.SCHEDULER_PATIENCE,
        min_lr=Config.MIN_LR,
    )

    early_stopping = EarlyStopping(
        patience=Config.EARLY_STOPPING_PATIENCE,
        min_delta=Config.MIN_DELTA,
    )

    use_amp = Config.USE_AMP and device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    for epoch in range(1, num_epochs + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{num_epochs}")
        print("=" * 60)

        # Training
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
        )

        # Validation
        val_loss = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Update scheduler
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEpoch Summary")
        print("-" * 40)
        print(f"Training loss   : {train_loss:.6f}")
        print(f"Validation loss : {val_loss:.6f}")
        print(f"Learning rate   : {current_lr:.8f}")

        # Early stopping and best checkpoint use
        # exactly the same improvement criterion.
        improved, should_stop = early_stopping(val_loss)

        if improved:

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                filepath=Config.BEST_MODEL_PATH,
                history=history,
            )

        # Always save the latest training state.
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            filepath=Config.LAST_MODEL_PATH,
            history=history,
        )

        # Update training visualization.
        plot_losses(
            history["train_loss"],
            history["val_loss"],
        )

        if should_stop:
            break

    return history["train_loss"], history["val_loss"]


# =========================================================
# DATASET AND DATALOADER
# =========================================================

def create_dataloaders(
    device: torch.device,
) -> Tuple[DataLoader, DataLoader]:
    """Create reproducible training and validation loaders."""

    common_args = {
        "clean_folder": Config.CLEAN_DIR,
        "noisy_folder": Config.NOISY_DIR,
        "sample_rate": Config.SAMPLE_RATE,
        "target_length": Config.TARGET_LENGTH,
    }

    # Separate dataset instances ensure that validation
    # always uses deterministic cropping.
    train_dataset = AudioDataset(
        **common_args,
        random_crop=True,
    )

    val_dataset = AudioDataset(
        **common_args,
        random_crop=False,
    )

    # Verify both datasets discovered identical file pairs.
    if train_dataset.file_pairs != val_dataset.file_pairs:
        raise RuntimeError(
            "Training and validation datasets have "
            "different file pair ordering."
        )

    dataset_size = len(train_dataset)

    if dataset_size < 2:
        raise ValueError(
            "At least two paired recordings are required."
        )

    # Reproducible random split.
    generator = torch.Generator().manual_seed(
        Config.RANDOM_SEED
    )

    indices = torch.randperm(
        dataset_size,
        generator=generator,
    ).tolist()

    # Optional dataset limit.
    if Config.MAX_SAMPLES is not None:
        indices = indices[:Config.MAX_SAMPLES]

    selected_size = len(indices)

    if selected_size < 2:
        raise ValueError(
            "Insufficient samples after applying MAX_SAMPLES."
        )

    train_size = int(
        Config.TRAIN_SPLIT * selected_size
    )

    val_size = selected_size - train_size

    if train_size == 0 or val_size == 0:
        raise ValueError("Invalid training/validation split.")

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(
        train_dataset,
        train_indices,
    )

    val_subset = Subset(
        val_dataset,
        val_indices,
    )

    print(f"\nTotal samples: {selected_size}")
    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")

    pin_memory = device.type == "cuda"

    loader_generator = torch.Generator().manual_seed(
        Config.RANDOM_SEED
    )

    common_loader_args = {
        "batch_size": Config.BATCH_SIZE,
        "num_workers": Config.NUM_WORKERS,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
        "persistent_workers": Config.NUM_WORKERS > 0,
    }

    train_loader = DataLoader(
        train_subset,
        shuffle=True,
        generator=loader_generator,
        **common_loader_args,
    )

    val_loader = DataLoader(
        val_subset,
        shuffle=False,
        **common_loader_args,
    )

    return train_loader, val_loader


# =========================================================
# MODEL INITIALIZATION
# =========================================================

def initialize_model(
    device: torch.device,
) -> nn.Module:
    """Initialize the UNetANC architecture."""

    model = UNetANC(
        in_channels=Config.INPUT_CHANNELS,
        base_channels=Config.BASE_CHANNELS,
        dropout=Config.DROPOUT,
    ).to(device)

    print("\nModel initialized.")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size()[1]}")

    return model


# =========================================================
# MAIN PIPELINE
# =========================================================

def main() -> None:
    """Execute the complete training pipeline."""

    print("\n" + "=" * 60)
    print("       UNETANC AUDIO DENOISING TRAINING")
    print("=" * 60)

    # 1. Reproducibility
    set_seed()

    # 2. Device setup
    device = Config.DEVICE

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    print(f"Mixed precision: {Config.USE_AMP and device.type == 'cuda'}")

    # 3. Output directories
    Config.OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    Config.CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 4. Dataset
    print("\nInitializing datasets...")

    train_loader, val_loader = create_dataloaders(device)

    # 5. Model
    model = initialize_model(device)

    # 6. Loss and optimizer
    criterion = nn.MSELoss()

    optimizer = AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY,
    )

    # 7. Training
    print("\nStarting training...")

    train_losses, val_losses = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=Config.NUM_EPOCHS,
        device=device,
    )

    # 8. Results
    if not val_losses:
        raise RuntimeError("Training did not complete any epochs.")

    best_val_loss = min(val_losses)

    print("\n" + "=" * 60)
    print("             TRAINING COMPLETED")
    print("=" * 60)

    print(f"Completed epochs: {len(train_losses)}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best checkpoint: {Config.BEST_MODEL_PATH}")
    print(f"Latest checkpoint: {Config.LAST_MODEL_PATH}")
    print(f"Loss plot: {Config.LOSS_PLOT_PATH}")

    print("=" * 60)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    except Exception as exc:
        print(f"\nTraining failed: {exc}")
        raise
