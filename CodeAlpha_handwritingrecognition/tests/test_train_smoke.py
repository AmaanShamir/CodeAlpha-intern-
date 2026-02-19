"""Smoke test for train.py

This smoke test runs the training loop for a single epoch on a tiny synthetic
in-memory dataset to ensure the training loop completes, checkpoints are written,
and basic logs are printed. This is NOT a full training validation test.
"""
import sys
from typing import Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset

import train


def _fake_get_dataloaders(dataset: str, batch_size: int, num_workers: int = 0, pin_memory: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return tiny train/val/test dataloaders using random tensors.

    Keeps the size small to make the smoke test fast (< few seconds).
    """
    # Create 12 small samples: (12, 1, 28, 28)
    n_samples = 12
    images = torch.randn(n_samples, 1, 28, 28)
    labels = torch.randint(0, 10, (n_samples,))

    dataset = TensorDataset(images, labels)

    # Split into train/val/test (8/2/2)
    train_ds = torch.utils.data.Subset(dataset, list(range(0, 8)))
    val_ds = torch.utils.data.Subset(dataset, list(range(8, 10)))
    test_ds = torch.utils.data.Subset(dataset, list(range(10, 12)))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


def test_train_smoke_runs_and_writes_checkpoint(tmp_path, capsys, monkeypatch):
    """Run `train.main()` for 1 epoch on a tiny dataset and assert checkpoint/logs.

    - Replaces `get_dataloaders` with a fast fake that returns small loaders.
    - Runs training for 1 epoch and ensures a checkpoint file is created.
    - Asserts that logs contain basic metric keys like 'Train loss' and 'Val   loss'.
    """
    # Monkeypatch the dataloader factory in the train module so we don't download datasets
    monkeypatch.setattr(train, "get_dataloaders", _fake_get_dataloaders)

    # Construct argv to run a single epoch and save checkpoints to tmp_path
    argv = [
        "train.py",
        "--dataset", "MNIST",
        "--batch-size", "4",
        "--epochs", "1",
        "--checkpoint-dir", str(tmp_path),
        "--checkpoint-interval", "1",
    ]

    monkeypatch.setattr(sys, "argv", argv)

    # Run main (should complete without raising)
    train.main()

    # Capture stdout and assert expected log keys are present
    captured = capsys.readouterr()
    stdout = captured.out
    assert "Train loss" in stdout
    assert "Val   loss" in stdout or "Val loss" in stdout

    # Check that checkpoint file(s) were created
    model_path = tmp_path / "last_model.pth"
    opt_path = tmp_path / "last_opt.pth"
    assert model_path.exists(), "Model checkpoint was not created"
    # Optimizer checkpoint may or may not be present depending on code path; check if it exists
    assert opt_path.exists(), "Optimizer checkpoint was not created"
