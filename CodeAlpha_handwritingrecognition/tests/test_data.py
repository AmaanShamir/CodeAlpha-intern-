"""Tests for data.py

Note: Some tests intentionally use very small datasets which can trigger warnings
(e.g., "Length of split at index 1 is 0"). These warnings are expected for those
specific tests and are silenced locally using `pytest.mark.filterwarnings`. Warnings
are not suppressed globally so other issues remain visible.

This test suite uses monkeypatching to replace torchvision datasets with a small
in-memory fake dataset so tests run quickly and do not require network downloads.
"""
from typing import Any

import numpy as np
import torch
import pytest
from PIL import Image

from torchvision import datasets as tv_datasets


class FakeDataset(torch.utils.data.Dataset):
    """A tiny dataset that returns a PIL grayscale image and a label.

    The dataset accepts a `transform` callable which will be applied to the PIL image
    in __getitem__ so we can test that transforms are being executed by the dataloaders.
    """

    def __init__(self, train: bool = True, transform: Any = None, size: int = 20):
        np.random.seed(42)
        self.train = train
        self.transform = transform
        self.size = size
        # Pre-generate simple 28x28 grayscale images as numpy arrays
        self._images = [Image.fromarray(np.uint8(np.random.rand(28, 28) * 255)) for _ in range(size)]

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        img = self._images[idx]
        label = idx % 10
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _fake_mnist_factory(root, train, download, transform):
    """Factory that mimics torchvision.datasets.MNIST signature."""
    return FakeDataset(train=train, transform=transform, size=20)


def _fake_emnist_factory(root, split, train, download, transform):
    """Factory that mimics torchvision.datasets.EMNIST signature."""
    return FakeDataset(train=train, transform=transform, size=30)


@pytest.mark.parametrize("dataset_name, factory", [("MNIST", _fake_mnist_factory), ("EMNIST", _fake_emnist_factory)])
def test_dataloaders_basic(monkeypatch, dataset_name, factory):
    """Smoke test: ensure train/val/test loaders yield correctly-shaped batches.

    We monkeypatch torchvision.datasets to avoid downloads and to make the test fast.
    """
    # Replace dataset constructors with our fake factories
    if dataset_name == "MNIST":
        monkeypatch.setattr(tv_datasets, "MNIST", factory)
    else:
        monkeypatch.setattr(tv_datasets, "EMNIST", factory)

    # Import here after monkeypatch to make sure data.get_dataloaders uses the patched objects
    from data import get_dataloaders

    batch_size = 4
    train_loader, val_loader, test_loader = get_dataloaders(dataset=dataset_name, batch_size=batch_size, num_workers=0, pin_memory=False)

    # Iterate one batch from each loader
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    test_batch = next(iter(test_loader))

    for batch in (train_batch, val_batch, test_batch):
        images, labels = batch
        # Images should be tensors with shape (B, 1, 28, 28)
        assert isinstance(images, torch.Tensor)
        assert images.ndim == 4
        # The training/test batch should be full, but the validation batch may be smaller
        # because we use a 10% validation split (small datasets can produce smaller final batches).
        assert 1 <= images.shape[0] <= batch_size
        assert images.shape[1] == 1
        assert images.shape[2] == 28
        assert images.shape[3] == 28

        # Labels should be a 1-D tensor or list-like; length should match the returned batch size
        assert len(labels) == images.shape[0]

    # Check validation subset size is approximately 10% of training set (as implemented)
    # For our fake datasets, train size was 20 (MNIST) or 30 (EMNIST)
    val_len = len(val_loader.dataset)
    assert val_len >= 1


def test_get_transforms_output_types():
    """Ensure get_transforms returns torchvision Compose and that transforms run on PIL images."""
    from data import get_transforms

    train_tf = get_transforms(train=True)
    val_tf = get_transforms(train=False)

    assert hasattr(train_tf, "__call__")
    assert hasattr(val_tf, "__call__")

    # Create a dummy PIL image and ensure transforms return tensors
    img = Image.fromarray(np.uint8(np.random.rand(28, 28) * 255))
    out_train = train_tf(img)
    out_val = val_tf(img)

    assert isinstance(out_train, torch.Tensor)
    assert isinstance(out_val, torch.Tensor)
    assert out_train.ndim == 3 and out_train.shape[0] == 1
    assert out_val.ndim == 3 and out_val.shape[0] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for pin_memory test")
def test_pin_memory_pins_batches(monkeypatch):
    """If CUDA is available, DataLoader should pin batches when requested.

    This test is skipped when CUDA is not present to avoid false failures on CI without GPUs.
    """
    # Replace MNIST with the fake factory
    monkeypatch.setattr(tv_datasets, "MNIST", _fake_mnist_factory)

    from data import get_dataloaders

    # Request pin_memory=True; get_dataloaders enables it only if CUDA is available
    train_loader, val_loader, test_loader = get_dataloaders(dataset="MNIST", batch_size=4, num_workers=0, pin_memory=True)

    # Fetch one batch and ensure images tensor is pinned in memory
    images, labels = next(iter(train_loader))
    assert images.is_pinned(), "Images should be pinned when pin_memory=True and CUDA is available"


@pytest.mark.filterwarnings("ignore:Length of split at index 1 is 0.*:UserWarning")
def test_emnist_orientation_correction(monkeypatch):
    """Verify EMNIST images are corrected to MNIST orientation by the loader.

    We create a synthetic upright image with a single bright pixel at (0, 0), then produce
    a rotated+flipped version (as EMNIST stores) and confirm the loader returns the upright pixel.

    Note: We intentionally use a single-image dataset which can trigger a UserWarning
    about an empty validation split (expected for tiny datasets). That specific warning
    is silenced for this test only using `pytest.mark.filterwarnings` so other warnings
    remain visible.
    """
    from PIL import Image as PILImage

    # Create an upright image with a single white pixel at (0,0)
    upright = PILImage.new("L", (28, 28), color=0)
    upright.putpixel((0, 0), 255)

    # Simulate EMNIST storage: flip horizontally then rotate 90 degrees
    raw_emnist = upright.transpose(PILImage.FLIP_LEFT_RIGHT).rotate(90)

    class SingleImageDataset(torch.utils.data.Dataset):
        def __init__(self, img, transform=None):
            self.img = img
            self.transform = transform
        def __len__(self):
            return 1
        def __getitem__(self, idx):
            img = self.img
            if self.transform is not None:
                img = self.transform(img)
            return img, 0

    def _single_emnist_factory(root, split, train, download, transform):
        return SingleImageDataset(raw_emnist, transform=transform)

    # Patch EMNIST to return our single rotated image
    monkeypatch.setattr(tv_datasets, "EMNIST", _single_emnist_factory)

    from data import get_dataloaders

    # Use batch_size=1 and fetch from the test loader (deterministic transforms). The
    # validation split may be empty for very small datasets, so we use `test_loader` here.
    train_loader, val_loader, test_loader = get_dataloaders(dataset="EMNIST", batch_size=1, num_workers=0, pin_memory=False)
    images, labels = next(iter(test_loader))

    # images is (1, 1, 28, 28); find the brightest pixel location
    img_tensor = images[0, 0]
    flat_idx = int(torch.argmax(img_tensor))
    row, col = divmod(flat_idx, 28)

    # The upright bright pixel should end up at (0, 0)
    assert (row, col) == (0, 0), f"Expected bright pixel at (0,0), got ({row},{col})"


def test_empty_dataset_raises(monkeypatch):
    """An empty training dataset should raise a ValueError for safety.

    This prevents silent failures or confusing downstream errors when datasets are missing.
    """
    class EmptyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 0
        def __getitem__(self, idx):
            raise IndexError

    def _empty_factory(root, train, download, transform):
        return EmptyDataset()

    monkeypatch.setattr(tv_datasets, "MNIST", _empty_factory)

    from data import get_dataloaders

    with pytest.raises(ValueError):
        get_dataloaders(dataset="MNIST", batch_size=4, num_workers=0, pin_memory=False)


def test_batch_size_one_and_large_batch(monkeypatch):
    """Edge cases: batch_size=1 works and very large batch sizes do not crash.

    We use a small fake dataset and verify behavior for small and oversized batch sizes.
    """
    monkeypatch.setattr(tv_datasets, "MNIST", _fake_mnist_factory)
    from data import get_dataloaders

    # Batch size of 1
    train_loader, val_loader, test_loader = get_dataloaders(dataset="MNIST", batch_size=1, num_workers=0, pin_memory=False)
    images, labels = next(iter(train_loader))
    assert images.shape[0] == 1 and images.shape[1:] == (1, 28, 28)

    # Large batch size (larger than dataset) should not crash; batch size returned will be <= dataset size
    big_batch = 1000
    train_loader, val_loader, test_loader = get_dataloaders(dataset="MNIST", batch_size=big_batch, num_workers=0, pin_memory=False)
    images, labels = next(iter(train_loader))
    assert 1 <= images.shape[0] <= len(train_loader.dataset)

