# Prompt-Conditioned Segmentation for Drywall QA

## Overview

This project implements a **text-conditioned semantic segmentation pipeline** for drywall quality inspection.

The goal is to segment regions corresponding to:

- Wall cracks
- Drywall taping / joint areas

The same segmentation model is conditioned using a prompt signal to produce different segmentation masks depending on the requested defect type.

This approach simulates **prompted segmentation behaviour** while remaining computationally efficient and suitable for constrained hardware environments.

---

## Dataset

Two datasets were used:

1. Drywall Join Detection Dataset  
2. Crack Detection Dataset  

Both datasets were originally annotated in **object detection (bounding box) format**, which required conversion into binary segmentation masks.

---

## Data Preprocessing

### 1. Bounding Box → Binary Mask Conversion

Since the assignment requires pixel-level segmentation, bounding boxes were converted into binary masks.

**Reasoning:**

- Enables training segmentation networks directly  
- Provides spatial supervision  
- Simple and deterministic conversion  
- Avoids additional annotation cost  

Each bounding box region was filled as foreground (value = 255).

---

### 2. Image Resizing (256 × 256)

All images and masks were resized to a fixed resolution.

**Reasoning:**

- Reduces GPU / CPU memory footprint  
- Ensures batch training feasibility  
- Standardises input tensor shape  
- Accelerates experimentation under time constraints  

---

### 3. Prompt Encoding (Text Conditioning)

Each sample includes a prompt label:

- `crack`
- `taping`

A **fourth input channel** was added to the image tensor:

- Value 0 → crack prompt  
- Value 1 → taping prompt  

**Reasoning:**

- Simulates text-conditioned segmentation  
- Allows a single model to learn multiple defect types  
- Lightweight alternative to multimodal transformers  
- Assignment-compliant approach  

---

### 4. Dataset Merging

Both datasets were merged into a unified segmentation dataset.

**Reasoning:**

- Enables joint training  
- Improves generalisation  
- Simplifies training pipeline  

---

## Model Architecture

### DeepLabV3+ with ResNet-18 Backbone

The chosen architecture is **DeepLabV3+**, implemented using `segmentation-models-pytorch`.

**Why DeepLabV3+?**

- Industry-proven semantic segmentation architecture  
- Excellent performance on thin / irregular structures (e.g., cracks)  
- Atrous convolutions provide large receptive field  
- Stable training on small datasets  
- Supports pretrained encoders  

**Why ResNet-18?**

- Lightweight  
- Faster convergence  
- Suitable for limited compute environments  

---

## Loss Function

A hybrid loss was used:

- Binary Cross Entropy (BCE)
- Dice Loss  

**Reasoning:**

- BCE stabilises pixel-wise classification  
- Dice improves overlap quality  
- Especially useful for imbalanced foreground regions  

---

## Evaluation Metrics

Performance was evaluated using:

- Dice Score  
- Intersection over Union (IoU)

These metrics measure segmentation overlap quality and are standard for defect segmentation tasks.

---

## Results

On a sampled evaluation subset:

- Mean Dice ≈ 0.88  
- Mean IoU ≈ 0.79  

These results demonstrate strong segmentation capability given limited training time and hardware constraints.

---

## Hardware Constraints

Training and inference were performed **without GPU acceleration** due to CUDA compatibility issues in the available environment.

Constraints included:

- CPU-only training
- Limited training epochs
- Reduced batch size
- Subsampled evaluation

Despite this, the pipeline achieved competitive segmentation performance.

---

## Pipeline Summary

1. Dataset download and preprocessing  
2. Bounding box to mask conversion  
3. Prompt encoding integration  
4. Model training (DeepLabV3+)  
5. Evaluation using Dice / IoU  
6. Submission mask generation  

---

## Future Improvements

- Proper GPU-accelerated training  
- Fine-tuning SAM / transformer-based models  
- Better mask generation from polygons  
- Data augmentation optimisation  
- Separate per-class performance reporting  

---

## Conclusion

This project demonstrates a practical implementation of prompt-conditioned segmentation using classical deep learning architectures under strict computational constraints. The solution balances engineering feasibility and segmentation performance.