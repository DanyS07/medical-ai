import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import os

from src.models.lung_unet import get_lung_unet
from src.data.lung_dataset import LungDataset


# -------- DICE LOSS --------
def dice_loss(pred, target):
    pred = torch.sigmoid(pred)
    smooth = 1e-6

    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


# -------- TRAIN FUNCTION --------
def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------- DATASET --------
    dataset = LungDataset(
        "data/lung_seg/images",
        "data/lung_seg/masks"
    )

    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8)

    print(f"Train size: {train_size}, Val size: {val_size}")

    # -------- MODEL --------
    model = get_lung_unet().to(device)

    # -------- LOSS + OPTIMIZER --------
    bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # -------- SAVE PATHS --------
    os.makedirs("outputs/models", exist_ok=True)
    best_model_path = "outputs/models/lung_unet.pth"
    checkpoint_path = "outputs/models/lung_unet_checkpoint.pth"

    best_val_loss = float("inf")

    num_epochs = 15

    for epoch in range(num_epochs):

        # -------- TRAIN --------
        model.train()
        train_loss = 0

        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)

            outputs = model(imgs)

            loss = bce(outputs, masks) + dice_loss(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # -------- VALID --------
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                masks = masks.to(device)

                outputs = model(imgs)
                loss = bce(outputs, masks) + dice_loss(outputs, masks)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss  : {val_loss:.4f}")

        # -------- SAVE BEST MODEL --------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print("Best model saved")

        # -------- CHECKPOINT --------
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val_loss
        }, checkpoint_path)

    print("\nTraining complete")


if __name__ == "__main__":
    train()