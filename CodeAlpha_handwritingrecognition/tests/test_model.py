"""Tests for CNNModel in model.py

Lightweight unit test that verifies forward pass output shape for a dummy batch.
Run with: python -m pytest -q
"""
import torch
from model import CNNModel


def test_cnn_forward_shape() -> None:
    """Instantiate the model and confirm forward pass returns expected shape.

    - Creates a dummy input batch of shape (8, 1, 28, 28)
    - Runs the forward pass and asserts output shape is (8, 10)
    """
    # Set a seed for reproducibility of dropout/batchnorm behavior
    torch.manual_seed(0)

    # Instantiate model for 10 classes
    model = CNNModel(num_classes=10)

    # Create a dummy batch (batch_size=8)
    batch = torch.randn(8, 1, 28, 28)

    # Forward pass
    outputs = model(batch)

    # Assert output shape
    assert isinstance(outputs, torch.Tensor)
    assert outputs.shape == (8, 10), f"Expected output shape (8, 10), got {outputs.shape}"

