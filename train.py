import json

import pandas as pd
import torch

from model import UNet
from data_prep import create_dataloaders, set_seed
from configs import *


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def dice_loss(logits, targets):

    predictions = torch.sigmoid(logits)

    intersection = (predictions * targets).sum()

    denominator = predictions.sum() + targets.sum()

    dice = (2.0 * intersection + 1e-7) / (
        denominator + 1e-7
    )

    return 1.0 - dice


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(DEVICE)

        # Original masks are 0 and 255.
        # Convert them to binary values 0 and 1.
        masks = (masks > 0).float().to(DEVICE)
        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = dice_loss(logits, masks)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def main():

    set_seed()
    train_loader, val_loader = create_dataloaders()
    model = UNet().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):
        print("Epoch",epoch + 1, "/", EPOCHS)

        train_loss = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        # Save model with the lowest validation loss
        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_loss,
                    "epoch": epoch + 1,
                    "seed": SEED,
                },
                MODEL_DIR / "best_unet.pth"
            )



    print("\nTraining completed.")
    print(f"Best validation loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()

