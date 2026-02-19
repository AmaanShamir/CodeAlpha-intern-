"""Tests for utils.py

Covers save/load helpers and device utilities.
Uses pytest fixtures (tmp_path) for temporary file operations and keeps tests small and focused.
"""
from typing import Any

import torch
import torch.nn as nn
import pytest

from utils import save_model, load_model, get_device, to_device


class TinyModel(nn.Module):
    """A minimal model used for testing save/load and device placement."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 2)


def test_save_and_load_model(tmp_path: Any) -> None:
    """Save a model to disk and load it back; assert parameters match."""
    model = TinyModel()

    # Path for temporary model file
    path = tmp_path / "tiny_model.pth"

    # Save the model state_dict
    assert save_model(model, str(path)) is True

    # Load the model using the same class
    loaded = load_model(TinyModel, str(path), device="cpu")
    assert loaded is not None

    # Compare state_dict tensors element-wise to ensure they match
    orig_state = model.state_dict()
    loaded_state = loaded.state_dict()
    assert orig_state.keys() == loaded_state.keys()
    for k in orig_state:
        assert torch.allclose(orig_state[k], loaded_state[k])

    # Failure case: loading from a non-existent path should return None
    missing = load_model(TinyModel, str(path) + ".missing", device="cpu")
    assert missing is None


def test_get_device_matches_torch() -> None:
    """get_device should reflect torch.cuda.is_available()."""
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert get_device() == expected


def test_to_device_tensor_and_model_and_containers() -> None:
    """Test to_device moves tensors, models, and containers correctly."""
    device = get_device()

    # Tensor move
    t = torch.randn(2, 3)
    t_dev = to_device(t, device)
    assert t_dev.device.type == device

    # Model move: parameters should be on the target device
    m = TinyModel()
    m_dev = to_device(m, device)
    # Grab first parameter and check its device
    p = next(m_dev.parameters())
    assert p.device.type == device

    # Containers: list, tuple, dict
    container = {
        "list": [torch.randn(1), torch.randn(1)],
        "tuple": (torch.randn(1),),
        "tensor": torch.randn(1),
    }

    moved = to_device(container, device)
    # Check nested elements' device
    assert isinstance(moved, dict)
    assert moved["list"][0].device.type == device
    assert moved["tuple"][0].device.type == device
    assert moved["tensor"].device.type == device

