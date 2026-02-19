"""
train.py

TASK-3: Handwritten Character Recognition
----------------------------------------
â€¢ Dataset: MNIST (digits), EMNIST (characters)
â€¢ Model: CNN (core requirement)
â€¢ Extendable to CRNN (future work â€“ not mixed here)

This script trains a CNN classifier for single handwritten characters.
"""

import argparse
import os
import platform
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

from data import get_dataloaders
from model import CNNModel
from utils import get_device, save_model


# ======================
# Training
# ======================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Eval", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


# ======================
# Plotting
# ======================
def plot_metrics(out_dir, train_losses, val_losses, train_acc, val_acc):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="Train")
    plt.plot(val_acc, label="Val")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics.png"))
    plt.close()


# ======================
# CLI
# ======================
def parse_args():
    parser = argparse.ArgumentParser(description="CNN Training (MNIST / EMNIST)")
    parser.add_argument("--dataset", choices=["MNIST", "EMNIST"], default="EMNIST")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


# ======================
# Main
# ======================
def main():
    args = parse_args()
    device = get_device()

    num_workers = 0 if platform.system() == "Windows" else 4
    pin_memory = device == "cuda"

    os.makedirs(args.results_dir, exist_ok=True)

    train_loader, val_loader, test_loader = get_dataloaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # TASK-3 compliant class counts
    num_classes = 10 if args.dataset == "MNIST" else 47

    model = CNNModel(num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    train_losses: List[float] = []
    val_losses: List[float] = []
    train_acc: List[float] = []
    val_acc: List[float] = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        va_loss, va_acc = evaluate(
            model, val_loader, criterion, device
        )

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_acc.append(tr_acc)
        val_acc.append(va_acc)

        print(f"Train Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f}")
        print(f"Val   Loss: {va_loss:.4f} | Acc: {va_acc:.4f}")

        save_model(
            model,
            os.path.join(args.results_dir, f"cnn_epoch_{epoch}.pth")
        )

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")

    save_model(model, os.path.join(args.results_dir, "final_model.pth"))
    plot_metrics(args.results_dir, train_losses, val_losses, train_acc, val_acc)


if __name__ == "__main__":
    main()

