from typing import Tuple
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image as PILImage

# ------------------------
# Reproducibility settings
# ------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ------------------------
# EMNIST correction helper
# ------------------------
def _emnist_correction(img: PILImage.Image) -> PILImage.Image:
    """Rotate -90 degrees and flip horizontally to correct EMNIST orientation."""
    return img.rotate(-90).transpose(PILImage.FLIP_LEFT_RIGHT)

# ------------------------
# Transforms
# ------------------------
def get_transforms(train: bool) -> transforms.Compose:
    mean = (0.1307,)
    std = (0.3081,)

    if train:
        return transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomCrop(28, padding=4),
            transforms.Grayscale(num_output_channels=1),
            transforms.RandomRotation(15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                shear=10
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(
                p=0.5,
                scale=(0.02, 0.33),
                ratio=(0.3, 3.3)
            ),
        ])

    return transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

# ------------------------
# Dataloaders
# ------------------------
def get_dataloaders(
    dataset: str,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:

    ds = dataset.strip().lower()
    data_dir = "./data"
    emnist_split = "balanced"

    train_transform = get_transforms(train=True)
    test_transform = get_transforms(train=False)

    if ds == "emnist":
        train_transform = transforms.Compose([
            transforms.Lambda(_emnist_correction),
            train_transform
        ])
        test_transform = transforms.Compose([
            transforms.Lambda(_emnist_correction),
            test_transform
        ])

    if ds == "mnist":
        full_train = datasets.MNIST(data_dir, train=True, download=True, transform=train_transform)
        test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=test_transform)
    elif ds == "emnist":
        full_train = datasets.EMNIST(
            data_dir, split=emnist_split,
            train=True, download=True, transform=train_transform
        )
        test_dataset = datasets.EMNIST(
            data_dir, split=emnist_split,
            train=False, download=True, transform=test_transform
        )
    else:
        raise ValueError("dataset must be 'MNIST' or 'EMNIST'")

    # Validation split
    val_fraction = 0.1
    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val

    generator = torch.Generator().manual_seed(SEED)
    train_subset, val_subset = random_split(full_train, [n_train, n_val], generator)

    # Reapply validation transforms
    if ds == "mnist":
        val_dataset = datasets.MNIST(data_dir, train=True, transform=test_transform)
    else:
        val_dataset = datasets.EMNIST(data_dir, split=emnist_split, train=True, transform=test_transform)

    val_subset = torch.utils.data.Subset(val_dataset, val_subset.indices)

    effective_pin = pin_memory and torch.cuda.is_available()

    train_loader = DataLoader(
        train_subset, batch_size=batch_size,
        shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=effective_pin
    )

    val_loader = DataLoader(
        val_subset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=effective_pin
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers,
        pin_memory=effective_pin
    )

    return train_loader, val_loader, test_loader

__all__ = ["get_transforms", "get_dataloaders"]

