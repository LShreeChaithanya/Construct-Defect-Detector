import os
import shutil
import csv


FINAL_ROOT = "final_dataset"
IMAGE_DIR = os.path.join(FINAL_ROOT, "images")
MASK_DIR = os.path.join(FINAL_ROOT, "masks")

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)

csv_rows = []


def process_split(split_path, prompt_label):

    for file in os.listdir(split_path):

        if file.endswith(".jpg") or file.endswith(".png"):

            src_img = os.path.join(split_path, file)

            mask_name = os.path.splitext(file)[0] + ".png"
            src_mask = os.path.join(split_path, "masks", mask_name)

            if not os.path.exists(src_mask):
                print(f"⚠ Mask missing for {file}")
                continue

            new_name = f"{prompt_label}_{file}"

            dst_img = os.path.join(IMAGE_DIR, new_name)
            dst_mask = os.path.join(MASK_DIR, os.path.splitext(new_name)[0] + ".png")

            shutil.copy(src_img, dst_img)
            shutil.copy(src_mask, dst_mask)

            csv_rows.append([new_name, prompt_label])


def process_dataset(root, prompt_label):

    for split in ["train", "valid", "test"]:

        split_path = os.path.join(root, split)

        if os.path.exists(split_path):
            print(f"Processing {split_path}")
            process_split(split_path, prompt_label)


# ===== PROCESS BOTH DATASETS =====

process_dataset("data/cracks_processed", "crack")
process_dataset("data/drywall_join_processed", "taping")


# ===== WRITE PROMPT CSV =====

with open(os.path.join(FINAL_ROOT, "prompts.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "prompt"])
    writer.writerows(csv_rows)

print("\n✅ Dataset merge complete.")