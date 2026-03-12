import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import segmentation_models_pytorch as smp
from tqdm import tqdm

from dataset import DrywallSegDataset


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("\n===== DEVICE INFO =====")

if torch.cuda.is_available():
    print("✅ CUDA is AVAILABLE")
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("GPU Memory Allocated:",
          round(torch.cuda.memory_allocated(0)/1024**2, 2), "MB")
else:
    print("❌ CUDA NOT AVAILABLE — Running on CPU")

print("=======================\n")


def dice_loss(pred, target):

    pred = torch.sigmoid(pred)

    smooth = 1e-6

    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    dice = (2 * intersection + smooth) / (union + smooth)

    return 1 - dice.mean()


def dice_score(pred, target):

    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    dice = (2 * intersection + 1e-6) / (union + 1e-6)

    return dice.mean()


def main():

    # ================= DATA =================

    dataset = DrywallSegDataset(img_size=256)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    # ================= MODEL =================

    model = smp.DeepLabV3Plus(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=4,
        classes=1
    ).to(DEVICE)

    # ================= LOSS =================

    bce = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    best_dice = 0

    # ================= TRAIN LOOP =================

    for epoch in range(20):

        model.train()

        train_loss = 0

        for imgs, masks in tqdm(train_loader):

            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            preds = model(imgs)

            loss = bce(preds, masks) + dice_loss(preds, masks)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        print(f"\nEpoch {epoch} Train Loss:", train_loss / len(train_loader))

        # ===== VALIDATION =====

        model.eval()

        val_dice = 0

        with torch.no_grad():

            for imgs, masks in val_loader:

                imgs = imgs.to(DEVICE)
                masks = masks.to(DEVICE)

                preds = model(imgs)

                val_dice += dice_score(preds, masks).item()

        val_dice /= len(val_loader)

        print("Validation Dice:", val_dice)

        if val_dice > best_dice:

            best_dice = val_dice

            torch.save(
                model.state_dict(),
                "best_model.pth"
            )

            print("⭐ Model Saved")

    print("Training Complete")


if __name__ == "__main__":
    main()