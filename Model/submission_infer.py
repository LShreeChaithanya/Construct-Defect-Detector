import os
import torch
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp

from dataset import DrywallSegDataset


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Running on:", DEVICE)


# ===== LOAD CSV (for filenames + prompts) =====

csv_path = os.path.join("..", "final_dataset", "prompts.csv")
df = pd.read_csv(csv_path)


# ===== DATASET =====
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


# ===== OUTPUT =====
os.makedirs("submission_masks", exist_ok=True)

MAX_IMAGES = 20


with torch.no_grad():

    for idx, (img, _) in enumerate(loader):

        if idx >= MAX_IMAGES:
            break

        img = img.to(DEVICE)

        pred = model(img)

        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()

        pred_np = (
            pred.squeeze()
            .cpu()
            .numpy() * 255
        ).astype(np.uint8)

        filename = df.iloc[idx]["filename"]
        prompt = df.iloc[idx]["prompt"]

        image_id = os.path.splitext(filename)[0]

        save_name = f"{image_id}__segment_{prompt}.png"

        cv2.imwrite(
            os.path.join("submission_masks", save_name),
            pred_np
        )


print("\n✅ Submission masks generated.")