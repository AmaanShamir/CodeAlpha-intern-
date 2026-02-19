"""Tests for predict.py

Creates a tiny synthetic image and a simple model checkpoint with a forced bias so the
predicted class is deterministic. Runs predict.predict() and verifies the output is
a valid digit for MNIST.
"""
import os
from PIL import Image
import torch
import numpy as np
import pytest

import predict
from model import CNNModel


def _create_sample_image(path):
    # Create a simple 28x28 grayscale image with a white pixel in the corner
    img = Image.new("L", (28, 28), color=0)
    img.putpixel((0, 0), 255)
    img.save(path)


def test_predict_on_synthetic_image(tmp_path, capsys):
    """Smoke test for predict: creates a model checkpoint with controlled biases and
    a synthetic image, then asserts predict() prints a valid digit.
    """
    # Paths
    img_path = tmp_path / "sample.png"
    ckpt_dir = tmp_path

    # Create sample image
    _create_sample_image(str(img_path))

    # Create a model and force deterministic prediction by zeroing weights and
    # setting a large bias on class 7 so argmax will be 7 regardless of input.
    model = CNNModel(num_classes=10)
    for p in model.parameters():
        if p.requires_grad:
            p.data.zero_()
    # Set final layer bias to favor class 7
    model.fc2.bias.data.zero_()
    model.fc2.bias.data[7] = 10.0

    # Save state_dict to ckpt_dir/last_model.pth
    ckpt_path = os.path.join(str(ckpt_dir), "last_model.pth")
    torch.save(model.state_dict(), ckpt_path)

    # Run prediction (should print Predicted digit: 7)
    predict.predict(str(img_path), dataset="MNIST", checkpoint_dir=str(ckpt_dir), device="cpu")
    captured = capsys.readouterr()
    out = captured.out.strip()

    assert "Predicted digit:" in out
    # Extract the numeric part and ensure it's an integer 0-9
    parts = out.split()
    digit = int(parts[-1])
    assert 0 <= digit <= 9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_predict_with_cuda(tmp_path, capsys):
    """Optional test: ensure predict works on CUDA if available."""
    img_path = tmp_path / "sample.png"
    ckpt_dir = tmp_path
    _create_sample_image(str(img_path))

    model = CNNModel(num_classes=10)
    for p in model.parameters():
        if p.requires_grad:
            p.data.zero_()
    model.fc2.bias.data[2] = 5.0
    torch.save(model.state_dict(), os.path.join(str(ckpt_dir), "last_model.pth"))

    predict.predict(str(img_path), dataset="MNIST", checkpoint_dir=str(ckpt_dir), device="cuda")
    captured = capsys.readouterr()
    assert "Predicted digit:" in captured.out

