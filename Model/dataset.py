import os
import pandas as pd
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class DrywallSegDataset(Dataset):

    def __init__(self, img_size=256):

        self.root = os.path.join("..", "final_dataset")

        self.img_dir = os.path.join(self.root, "images")
        self.mask_dir = os.path.join(self.root, "masks")

        csv_path = os.path.join(self.root, "prompts.csv")

        self.df = pd.read_csv(csv_path)

        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        filename = row["filename"]
        prompt = row["prompt"]

        img_path = os.path.join(self.img_dir, filename)
        mask_path = os.path.join(
            self.mask_dir,
            os.path.splitext(filename)[0] + ".png"
        )

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)

        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size))

        mask = (mask > 127).astype(np.float32)

        # -------- Prompt Encoding --------
        if prompt == "crack":
            prompt_val = 0.0
        else:
            prompt_val = 1.0

        prompt_channel = np.ones(
            (self.img_size, self.img_size),
            dtype=np.float32
        ) * prompt_val

        # -------- Stack Channels --------
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))

        image = np.concatenate(
            [image, prompt_channel[np.newaxis, :, :]],
            axis=0
        )

        mask = mask[np.newaxis, :, :]

        return torch.tensor(image), torch.tensor(mask)