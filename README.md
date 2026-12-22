 <div align="center">

# Neuronal Microscopy Segmentation

## 🏆 Competition Leaderboard

Track the latest competition results and compare submissions:

**[View the Live Leaderboard](https://tugaahmed.github.io/neuronal-segmentation-challenge/competition/leaderboard/leaderboard.html)**

### A Benchmark for Binary Segmentation of Fluorescent Neuronal Cells

[![Dataset](https://img.shields.io/badge/Dataset-Fluorescent_Neuronal_Cells_v2-green)](https://amsacta.unibo.it/7347/) [![Task](https://img.shields.io/badge/Task-Binary_Segmentation-blue)](#overview) [![Resolution](https://img.shields.io/badge/Resolution-800×600-orange)](#dataset) [![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

## Overview

**Neuronal Microscopy Segmentation** is a binary semantic segmentation benchmark based on fluorescent microscopy images of neuronal cells. The competition aims to evaluate and compare segmentation algorithms on their ability to identify annotated neuronal structures from microscopy images.

Participants are provided with labeled training images and unlabeled test images. The objective is to develop a segmentation model that predicts a binary mask for each test image.

**Task:** Binary semantic segmentation  
**Dataset:** Fluorescent Neuronal Cells v2  
**Training samples:** 212 image-mask pairs  
**Test samples:** 70 images  
**Image resolution:** 800 × 600 pixels  
**Baseline architecture:** U-Net  
**Training loss:** Soft Dice Loss  
**Evaluation metric:** Dice Loss (lower is better)

---

## Dataset

The competition dataset is derived from **Fluorescent Neuronal Cells v2**, a publicly available fluorescent microscopy dataset.

### Data source

The original dataset is available through the University of Bologna's AMS Acta repository:

- [Fluorescent Neuronal Cells v2 – Dataset](https://amsacta.unibo.it/7347/)
- [Original dataset archive](https://amsacta.unibo.it/7347/28/green.zip)
- [Associated research paper](https://doi.org/10.1038/s41597-024-03005-9)

The original dataset includes image data and annotations in several formats. This competition uses the PNG images and corresponding binary segmentation masks.

### Dataset split

A total of 282 matched image-mask pairs were collected and randomly divided into training and test sets.

| Split | Images | Masks |
|---|---:|---:|
| Training | 212 | 212 |
| Test | 70 | Hidden |
| **Total** | **282** | **282** |

The split is reproducible using random seed `25`.

### Dataset modification

The original images have a resolution of 1600 × 1200 pixels. To reduce computational requirements and provide a consistent input size for all participants, images and masks are resized during dataset preparation.

| Modification | Description |
|---|---|
| Image resizing | 1600 × 1200 → 800 × 600 using bilinear interpolation |
| Mask resizing | 1600 × 1200 → 800 × 600 using nearest-neighbor interpolation |
| File renaming | Original filenames are replaced with anonymous identifiers |
| Dataset splitting | 212 training pairs and 70 test images |

Original source files are not modified. The competition dataset contains the resized versions.

### Annotation example

![Sample fluorescent microscopy image and corresponding binary segmentation mask](docs/assets/sample_image_mask.png)

The example shows a fluorescent microscopy image alongside its corresponding ground-truth binary segmentation mask.

- **Image:** Original fluorescent microscopy input.
- **Mask:** Binary annotation identifying the foreground structures.
- **Background:** 0 (black).
- **Foreground:** 255 (white).

The annotations represent the labeled foreground structures in the dataset; they should not be interpreted as necessarily containing every neuronal structure visible in an image.

---

## Repository Structure

```text
neuronal-microscopy-segmentation/
│
├── public/
│   ├── train/
│   │   ├── images/              # 212 training images
│   │   └── masks/               # 212 ground-truth masks
│   │
│   └── test/
│       └── images/              # 70 test images
│
├── private/
│   └── test_masks/              # Hidden test ground-truth masks
│
├── code/
│   ├── configs.py               # Configuration and hyperparameters
│   ├── model.py                 # U-Net architecture
│   ├── data_prep.py             # Dataset and DataLoader
│   ├── train.py                 # Model training and validation
│   └── test.py                  # Prediction and evaluation
│
├── models/
│   └── best_unet.pth            # Best baseline checkpoint
│
├── images/
│   └── sample_image_mask.png
├── requirements.txt
├── LICENSE
└── README.md
```

**Note:** The `private/` directory contains organizer-only files and is not distributed to participants.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/TugaAhmed/neuronal-microscopy-segmentation.git

cd neuronal-microscopy-segmentation
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The baseline is implemented using Python and PyTorch.

---

## Baseline

A simple U-Net architecture is provided as the initial benchmark for the competition.

The baseline is trained from scratch using the 212 labeled training images.

### Architecture

The baseline uses a lightweight encoder-decoder U-Net with skip connections.

| Component | Channels |
|---|---:|
| Input | 3 |
| Encoder 1 | 16 |
| Encoder 2 | 32 |
| Bottleneck | 64 |
| Decoder 1 | 32 |
| Decoder 2 | 16 |
| Output | 1 |

The network produces a single-channel output containing segmentation logits. A sigmoid activation is applied to obtain foreground probabilities.

The best model checkpoint is selected based on validation Dice Loss.

### Run the baseline

From the repository root:

```bash
python code/train.py
```

The best model checkpoint is saved as:

```text
models/best_unet.pth
```

### Generate test predictions

After training:

```bash
python code/test.py
```
The output masks use:

- `0`: Background
- `255`: Foreground

Participants should generate one prediction mask for every test image, retaining its corresponding anonymous filename.

---

## Baseline Results

The baseline performance is reported using Dice Loss on the validation and hidden test sets.

| Evaluation | Samples | Dice Loss |
|---|---:|---:|
| Validation | 43* | **0.8663** |
| Hidden test | 70 | **0.6315** |

Lower Dice Loss indicates better segmentation performance.

The validation score is calculated during training using soft Dice Loss. The hidden test score is calculated by comparing the saved binary prediction masks against the private ground-truth masks.

---

## Evaluation Metrics

The primary evaluation metric is **Dice Loss**, derived from the Dice coefficient.

### 1. Dice Coefficient

The Dice coefficient measures the overlap between the predicted segmentation and the ground-truth mask.

\[
Dice = \frac{2TP+\epsilon}{2TP+FP+FN+\epsilon}
\]

Where:

- TP: True positives
- FP: False positives
- FN: False negatives
- ε: Small smoothing constant to avoid division by zero.

The Dice coefficient ranges from 0 to 1, where 1 indicates perfect overlap.

### 2. Dice Loss

Dice Loss is defined as:

\[
Dice\ Loss = 1-Dice
\]

A lower value indicates better segmentation performance.

The baseline uses Soft Dice Loss during training, calculated from sigmoid probabilities and binary ground-truth masks. Competition evaluation uses binary masks after thresholding predictions.

### 3. Intersection over Union (IoU)

IoU, also known as the Jaccard Index, measures the intersection between the predicted and ground-truth foreground regions relative to their union.

\[
IoU = \frac{TP}{TP+FP+FN}
\]

IoU ranges from 0 to 1, with higher values indicating better segmentation.

**Metric reporting:** Dice Loss is the baseline's training and evaluation metric. Dice coefficient and IoU can additionally be reported to provide more interpretable measures of segmentation overlap.

---

## Competition Rules

1. Participants may use the available training images and masks.
2. Test images are provided without their ground-truth masks.
3. Test ground-truth masks must remain private and must not be used for training or model selection.
4. Predictions must use 0 for background and 255 for foreground.
5. Each prediction must have the same filename and dimensions as its corresponding test image.
6. All submitted predictions must cover the complete test set.

---

## License

The competition code is released under the MIT License.

The original Fluorescent Neuronal Cells v2 dataset is distributed under its original CC BY 4.0 license. Please refer to the original dataset repository for attribution and reuse conditions.

---



