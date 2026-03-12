import os
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp

from dataset import DrywallSegDataset


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("\nRunning on:", DEVICE)


def dice_score(pred, target):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * intersection + 1e-6) / (union + 1e-6)


def iou_score(pred, target):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)


# ===== DATA =====
dataset = DrywallSegDataset(img_size=256)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False
)


# ===== MODEL =====
model = smp.DeepLabV3Plus(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=4,
    classes=1
).to(DEVICE)

model.load_state_dict(
    torch.load("best_model.pth", map_location=DEVICE)
)

model.eval()


# ===== OUTPUT DIR =====
os.makedirs("predictions", exist_ok=True)


total_dice = 0
total_iou = 0
count = 0

MAX_IMAGES = 20


# ===== INFERENCE =====
with torch.no_grad():

    for idx, (img, mask) in enumerate(loader):

        if idx >= MAX_IMAGES:
            break

        img = img.to(DEVICE)
        mask = mask.to(DEVICE)

        pred = model(img)

        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()

        dice = dice_score(pred, mask)
        iou = iou_score(pred, mask)

        total_dice += dice.item()
        total_iou += iou.item()
        count += 1

        pred_np = (
            pred.squeeze()
            .cpu()
            .numpy() * 255
        ).astype(np.uint8)

        cv2.imwrite(
            f"predictions/pred_{idx}.png",
            pred_np
        )


print("\n===== FINAL RESULTS (20 images) =====")
print("Mean Dice:", total_dice / count)
print("Mean IoU:", total_iou / count)