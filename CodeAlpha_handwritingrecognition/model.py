"""model.py

Convolutional neural network for handwritten character recognition.

Defines:
- CNNModel(nn.Module): configurable classifier with reproducible initialization.

Design notes:
- Input: 1x28x28 grayscale images (MNIST/EMNIST)
- Uses three Conv->BN->ReLU->MaxPool blocks with Dropout after pooling
- Final classifier is two Linear layers ending with `num_classes` outputs
"""
from typing import Any

import torch
import torch.nn as nn


# Reproducibility: set a module-level seed used for parameter initialization
SEED = 42
torch.manual_seed(SEED)


class CNNModel(nn.Module):
    """Simple CNN for handwritten character recognition.

    Architecture (high-level):
        (Conv -> BatchNorm -> ReLU -> MaxPool -> Dropout) x 3
        Flatten -> Linear -> ReLU -> Dropout -> Linear (logits)

    Args:
        num_classes (int): Number of target classes (e.g., 10 for MNIST).

    Example:
        model = CNNModel(num_classes=10)
        logits = model(torch.randn(8, 1, 28, 28))  # (batch, channels, H, W)
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # Store for reference
        self.num_classes = num_classes

        # Block 1: 1 -> 32
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2)  # 28 -> 14
        self.drop1 = nn.Dropout2d(p=0.1)

        # Block 2: 32 -> 64
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2)  # 14 -> 7
        self.drop2 = nn.Dropout2d(p=0.2)

        # Block 3: 64 -> 128
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2)  # 7 -> 3
        self.drop3 = nn.Dropout2d(p=0.3)

        # Compute flattened feature size after conv blocks for 28x28 input
        # After three 2x2 pools: 28 -> 14 -> 7 -> 3
        flattened_size = 128 * 3 * 3

        # Fully connected head
        self.fc1 = nn.Linear(flattened_size, 256)
        self.dropout_fc = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(256, self.num_classes)

        # Activation
        self.relu = nn.ReLU(inplace=True)

        # Initialize weights for reproducibility and better training
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights with Kaiming-normal for convs and Xavier for linears."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 28, 28).

        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        # Block 1
        x = self.conv1(x)          # Conv -> (B, 32, 28, 28)
        x = self.bn1(x)            # BatchNorm
        x = self.relu(x)           # ReLU
        x = self.pool1(x)          # MaxPool -> (B, 32, 14, 14)
        x = self.drop1(x)          # Dropout

        # Block 2
        x = self.conv2(x)          # (B, 64, 14, 14)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)          # (B, 64, 7, 7)
        x = self.drop2(x)

        # Block 3
        x = self.conv3(x)          # (B, 128, 7, 7)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool3(x)          # (B, 128, 3, 3)
        x = self.drop3(x)

        # Flatten for the fully connected head
        x = torch.flatten(x, start_dim=1)  # (B, 128*3*3)

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout_fc(x)
        x = self.fc2(x)

        # Output logits (no softmax; combine with CrossEntropyLoss which expects logits)
        return x


__all__ = ["CNNModel"]

