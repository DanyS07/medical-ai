import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from collections import Counter
import os
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms

from src.models.xray_model import get_xray_model
from src.data.xray_loader import XrayDataset


def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    best_model_path = "outputs/models/best_model.pth"

    # ---------------- TRANSFORMS ----------------
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # ---------------- DATASET ----------------
    full_dataset = XrayDataset(
        csv_file="data/xray/Data_Entry_2017_v2020.csv",
        img_dir="data/xray/images",
        mask_dir="data/lung_seg/masks_combined",
        transform=None,
        use_mask=False  # 🔥 DISABLED
    )

    labels = full_dataset.labels
    indices = list(range(len(full_dataset)))

    train_idx, val_idx = train_test_split(
        indices, test_size=0.1, stratify=labels, random_state=42
    )

    train_dataset = XrayDataset(
        csv_file="data/xray/Data_Entry_2017_v2020.csv",
        img_dir="data/xray/images",
        mask_dir="data/lung_seg/masks_combined",
        transform=train_transform,
        use_mask=False  # 🔥 DISABLED
    )

    val_dataset = XrayDataset(
        csv_file="data/xray/Data_Entry_2017_v2020.csv",
        img_dir="data/xray/images",
        mask_dir="data/lung_seg/masks_combined",
        transform=val_transform,
        use_mask=False  # 🔥 DISABLED
    )

    train_dataset = Subset(train_dataset, train_idx)
    val_dataset = Subset(val_dataset, val_idx)

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # ---------------- SAMPLER ----------------
    train_labels = [labels[i] for i in train_idx]
    print("Train distribution:", Counter(train_labels))

    class_counts = [len(train_labels) - sum(train_labels), sum(train_labels)]
    weights = [1.0 / class_counts[int(l)] for l in train_labels]

    sampler = WeightedRandomSampler(weights, len(weights))

    # 🔥 Stable DataLoader (Windows-safe)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        sampler=sampler,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # ---------------- MODEL ----------------
    model = get_xray_model().to(device)

    if hasattr(model, "backbone"):
        for param in model.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")

    # ---------------- LOSS ----------------
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_loss = float("inf")
    patience = 3
    counter = 0

    num_epochs = 10

    for epoch in range(num_epochs):

        # ===== TRAIN =====
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.unsqueeze(1).to(device)

            outputs, _ = model(images)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.unsqueeze(1).to(device)

                outputs, _ = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()

                correct += (preds == labels).sum().item()
                total += labels.numel()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = correct / total

        all_preds = [int(p[0]) for p in all_preds]
        all_labels = [int(l[0]) for l in all_labels]

        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"\nEpoch {epoch+1}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss  : {val_loss:.4f}")
        print(f"Val Acc   : {val_acc:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print("Best model saved")
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping triggered")
            break

        if epoch == 3 and hasattr(model, "backbone"):
            print("Unfreezing backbone...")
            for param in model.backbone.parameters():
                param.requires_grad = True

    # ---------------- PLOTS ----------------
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.savefig("outputs/loss_curve.png")
    plt.close()

    plt.figure()
    plt.plot(val_accuracies, label="Val Accuracy")
    plt.legend()
    plt.savefig("outputs/accuracy_curve.png")
    plt.close()

    print("\nTraining complete.")


if __name__ == "__main__":
    train()