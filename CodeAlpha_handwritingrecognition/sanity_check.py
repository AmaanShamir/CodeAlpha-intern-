"""sanity_check.py

Lightweight script to verify project dependencies and dataloaders at a glance.

- Tries to import key libraries and reports success/failure.
- Instantiates MNIST dataloaders (batch_size=4), fetches one batch from train/val/test,
  prints shapes, and runs simple assertions.

Run with:
    python sanity_check.py
"""
from typing import Any, Sequence
import sys


def try_imports(modules: Sequence[str]) -> None:
    """Attempt to import each module in `modules` and raise ImportError if any fail.

    Prints a success message if all imports succeed.
    """
    missing = []
    for mod in modules:
        try:
            __import__(mod)
        except Exception as e:  # catch broad exceptions to report import issues clearly
            missing.append((mod, str(e)))

    if missing:
        print("Import errors detected:")
        for mod, err in missing:
            print(f" - {mod}: {err}")
        raise ImportError("One or more required modules failed to import.")

    print("All imports successful!")


def fetch_one_batch(loader: Any) -> Any:
    """Fetch a single batch from a DataLoader (iterator).

    Returns the (images, labels) tuple. Raises StopIteration if the loader is empty.
    """
    return next(iter(loader))


def assert_batch_properties(images: Any, labels: Any, batch_size: int) -> None:
    """Assert that images and labels conform to expected shapes and ranges for MNIST.

    - images must be a torch.Tensor with shape (batch_size, 1, 28, 28)
    - labels must be integers in [0, 9]
    """
    # Import here to keep top-level import checks earlier in control
    import torch

    # Images: check tensor shape
    if not isinstance(images, torch.Tensor):
        raise AssertionError(f"Images must be a torch.Tensor, got {type(images)}")
    if images.shape != (batch_size, 1, 28, 28):
        raise AssertionError(f"Unexpected image shape: {images.shape}, expected {(batch_size,1,28,28)})")

    # Labels: accept tensor or sequence
    if isinstance(labels, torch.Tensor):
        labels_list = labels.tolist()
    else:
        labels_list = list(labels)

    if len(labels_list) != batch_size:
        raise AssertionError(f"Labels length {len(labels_list)} does not match batch size {batch_size}")

    # Check label ranges
    for l in labels_list:
        if not (isinstance(l, int) or (hasattr(l, 'item'))):
            raise AssertionError(f"Label {l} is not an integer-like value")
        val = int(l)
        if not (0 <= val <= 9):
            raise AssertionError(f"Label {val} is out of expected MNIST range 0-9")


def main() -> None:
    """Main entrypoint for the sanity check script."""
    # First, verify imports for quick debugging
    required_modules = [
        "torch",
        "torchvision",
        "tqdm",
        "matplotlib",
        "sklearn",
        "seaborn",
        "numpy",
        "PIL",
        "pytest",
    ]

    try:
        try_imports(required_modules)
    except ImportError:
        print("Please install the missing packages (e.g., `pip install -r requirements.txt`) and try again.")
        sys.exit(1)

    # Now import dataloader helper and run a small smoke test
    try:
        from data import get_dataloaders
    except Exception as e:
        print(f"Failed to import get_dataloaders from data.py: {e}")
        sys.exit(1)

    batch_size = 4

    try:
        # Instantiate MNIST dataloaders (lightweight)
        train_loader, val_loader, test_loader = get_dataloaders(dataset="MNIST", batch_size=batch_size, num_workers=0, pin_memory=False)

        # Fetch one batch from each loader
        train_images, train_labels = fetch_one_batch(train_loader)
        val_images, val_labels = fetch_one_batch(val_loader)
        test_images, test_labels = fetch_one_batch(test_loader)

        # Print shapes for quick visual verification
        print("Train  batch - images shape:", getattr(train_images, "shape", type(train_images)), "labels shape/len:", getattr(train_labels, "shape", len(train_labels)))
        print("Val    batch - images shape:", getattr(val_images, "shape", type(val_images)), "labels shape/len:", getattr(val_labels, "shape", len(val_labels)))
        print("Test   batch - images shape:", getattr(test_images, "shape", type(test_images)), "labels shape/len:", getattr(test_labels, "shape", len(test_labels)))

        # Run assertions
        assert_batch_properties(train_images, train_labels, batch_size)
        assert_batch_properties(val_images, val_labels, batch_size)
        assert_batch_properties(test_images, test_labels, batch_size)

    except Exception as e:
        print("Sanity check failed:", e)
        sys.exit(1)

    print("Sanity check passed âœ…")


if __name__ == "__main__":
    main()

