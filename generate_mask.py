import json
import os
import cv2
import numpy as np
from tqdm import tqdm


def generate_masks(split_path):

    ann_file = os.path.join(split_path, "_annotations.coco.json")

    if not os.path.exists(ann_file):
        print(f"⚠ Skipping {split_path} (no annotation file)")
        return

    with open(ann_file) as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}

    mask_dir = os.path.join(split_path, "masks")
    os.makedirs(mask_dir, exist_ok=True)

    print(f"Generating masks for {split_path}")

    for ann in tqdm(coco["annotations"]):

        img_info = images[ann["image_id"]]

        h = img_info["height"]
        w = img_info["width"]
        file_name = img_info["file_name"]

        mask = np.zeros((h, w), dtype=np.uint8)

        x, y, bw, bh = ann["bbox"]

        x1 = int(x)
        y1 = int(y)
        x2 = int(x + bw)
        y2 = int(y + bh)

        mask[y1:y2, x1:x2] = 255

        mask_name = os.path.splitext(file_name)[0] + ".png"

        cv2.imwrite(
            os.path.join(mask_dir, mask_name),
            mask
        )


def process_dataset(root):

    print(f"\nProcessing dataset: {root}")

    for split in ["train", "valid", "test"]:

        split_path = os.path.join(root, split)

        if os.path.exists(split_path):
            generate_masks(split_path)
        else:
            print(f"⚠ Split not found: {split_path}")


# ===== RUN FOR BOTH DATASETS =====

process_dataset("data/drywall_join_processed")
process_dataset("data/cracks_processed")