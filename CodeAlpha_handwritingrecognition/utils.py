"""
utils.py

Utility helpers for model saving/loading and device management.

Functions:
- save_model(model, path, out_dir)
- load_model(model_class, path, device)
- get_device()
- to_device(obj, device)
"""

from typing import Any, Callable, Optional
import os

import torch
import torch.nn as nn


def save_model(model: nn.Module, path: str, out_dir: str = "") -> bool:
    """
    Save a PyTorch model's state_dict safely.

    Args:
        model (nn.Module): Model instance whose state_dict will be saved.
        path (str): Filename for the saved model (e.g., 'final_model.pth').
        out_dir (str, optional): Directory to save the model. Defaults to current dir.

    Returns:
        bool: True if save succeeded, False otherwise.
    """
    try:
        # Determine full path
        save_path = os.path.join(out_dir or ".", path)
        dir_name = os.path.dirname(save_path)
        os.makedirs(dir_name, exist_ok=True)

        torch.save(model.state_dict(), save_path)
        print(f"Model saved successfully to {save_path}")
        return True

    except Exception as exc:
        print(f"Failed to save model to {save_path}: {exc}")
        return False


def load_model(
    model_class: Callable[[], nn.Module],
    path: str,
    device: str = "cpu"
) -> Optional[nn.Module]:
    """
    Load a model from a saved state_dict.

    Args:
        model_class (Callable): Class constructor for the model.
        path (str): Path to the saved state_dict.
        device (str, optional): Device to map the model to. Defaults to "cpu".

    Returns:
        nn.Module or None: Loaded model if successful, else None.
    """
    if not os.path.exists(path):
        print(f"Model file not found at: {path}")
        return None

    try:
        model = model_class()
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        print(f"Model loaded successfully from {path}")
        return model

    except Exception as exc:
        print(f"Failed to load model from {path}: {exc}")
        return None


def get_device() -> str:
    """Return the preferred device string ('cuda' if available, else 'cpu')."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_device(obj: Any, device: str) -> Any:
    """
    Move tensors, models, or collections to the specified device.

    Args:
        obj: Tensor, nn.Module, or collection of these.
        device: Device string ('cpu' or 'cuda').

    Returns:
        Object on the specified device.
    """
    if isinstance(obj, nn.Module):
        return obj.to(device)

    if isinstance(obj, torch.Tensor):
        return obj.to(device)

    if isinstance(obj, list):
        return [to_device(x, device) for x in obj]

    if isinstance(obj, tuple):
        return tuple(to_device(x, device) for x in obj)

    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}

    return obj


__all__ = ["save_model", "load_model", "get_device", "to_device"]

