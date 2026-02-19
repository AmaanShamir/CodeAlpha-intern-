"""
predict.py

Robust inference script for handwritten digit / character recognition.
Automatically adapts to MNIST and EMNIST checkpoints.
"""

from typing import Optional
import argparse
import os

from PIL import Image, ImageOps
import torch
from torchvision import transforms

from model import CNNModel
from utils import load_model, get_device


# ======================
# Constants
# ======================
EMNIST_BYCLASS_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


# ======================
# Argument parsing
# ======================
def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on a single handwritten image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--dataset", choices=["MNIST", "EMNIST"], default="MNIST")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pth file or directory containing last_model.pth")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


# ======================
# Image preprocessing
# ======================
def get_transform(dataset: str) -> transforms.Compose:
    """Return preprocessing transforms for inference."""
    mean, std = (0.1307,), (0.3081,)

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),

        # ðŸ”¥ Critical fix: MNIST / EMNIST expect white digit on black background
        transforms.Lambda(lambda img: ImageOps.invert(img)),

        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])


# ======================
# Label decoding
# ======================
def decode_emnist(idx: int, num_classes: int) -> str:
    """Decode EMNIST prediction index to character."""
    if num_classes == 26:
        return chr(ord('A') + idx)
    elif num_classes == 47:
        return EMNIST_BYCLASS_MAP[idx] if idx < len(EMNIST_BYCLASS_MAP) else f"idx_{idx}"
    else:
        return f"class_{idx}"


# ======================
# Model utilities
# ======================
def infer_num_classes_from_checkpoint(model_path: str) -> int:
    """Infer number of output classes from checkpoint."""
    state = torch.load(model_path, map_location="cpu")

    # Handle wrapped checkpoints
    if "state_dict" in state:
        state = state["state_dict"]

    for k, v in state.items():
        if k.endswith("fc2.weight"):
            return v.shape[0]

    raise RuntimeError("Could not infer number of classes from checkpoint.")


# ======================
# Prediction
# ======================
def predict(
    image_path: str,
    dataset: str = "MNIST",
    checkpoint_path: str = "checkpoints",
    device: Optional[str] = None
):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Resolve checkpoint
    if checkpoint_path.endswith(".pth"):
        model_path = checkpoint_path
    else:
        model_path = os.path.join(checkpoint_path, "last_model.pth")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    device = device or get_device()

    # ðŸ”¥ Auto-detect number of classes
    num_classes = infer_num_classes_from_checkpoint(model_path)

    # Safety check
    if dataset == "MNIST" and num_classes != 10:
        print(f"âš ï¸ Warning: MNIST selected but checkpoint has {num_classes} classes")

    if dataset == "EMNIST" and num_classes not in (26, 47):
        print(f"âš ï¸ Warning: EMNIST selected with unusual class count: {num_classes}")

    # Load model
    model = load_model(lambda: CNNModel(num_classes=num_classes), model_path, device)
    if model is None:
        raise RuntimeError("Failed to load model.")

    model.eval()

    # Preprocess image
    tf = get_transform(dataset)
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        logits = model(x)
        pred = torch.argmax(logits, dim=1).item()

    # Output
    if num_classes == 10:
        print(f"Predicted digit: {pred}")
    else:
        char = decode_emnist(pred, num_classes)
        print(f"Predicted character: {char} (index {pred})")


# ======================
# Entry point
# ======================
if __name__ == "__main__":
    args = parse_args()
    predict(
        args.image,
        dataset=args.dataset,
        checkpoint_path=args.checkpoint,
        device=args.device
    )

