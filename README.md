<h1 align="center">🚁 UAV-Based Human Detection in Crowded Scenes</h1>

<p align="center">
  YOLO26s + SAHI for detecting small, densely packed people in aerial (drone) images, trained on the C2A dataset.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="Ultralytics" src="https://img.shields.io/badge/Ultralytics-YOLO26-informational">
  <img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0-green">
</p>

---

## 📌 Overview

Finding people in drone images matters for search and rescue, disaster response, crowd monitoring and surveillance. It is hard because people are **tiny** (on average a person covers only ~0.16% of the image), scenes are **crowded**, and people occlude each other.

This project trains a **YOLO26s** detector on the **C2A dataset** and shows how **SAHI** (Slicing Aided Hyper Inference) improves detection of small people at inference time, with no retraining.

**What's in this repo**

| File | What it does |
|---|---|
| `eda.py` | Dataset checks and exploratory analysis (stats + plots) |
| `train.py` | Trains YOLO26s on C2A |
| `evaluate.py` | Compares YOLO26s vs YOLO26s + SAHI on a split |
| `predict.py` | Detects people in your own images |
| `plot_training.py` | Draws training curves from Ultralytics' `results.csv` |
| `utils.py` | Helper functions shared by the scripts |
| `models/best.pt` | The trained model weights (YOLO26s, 960 px, 30 epochs) |
| `configs/data.yaml` | Dataset config. You edit the `path:` line once |
| `results/` | Saved metrics (CSV) |
| `assets/` | Images used in this README |

---

## 📊 Results

### Test set: YOLO26s vs YOLO26s + SAHI

2,043 test images, confidence threshold 0.25, IoU 0.5 for matching, SAHI slice 640 px with 20% overlap.

| Metric | YOLO26s | YOLO26s + SAHI |
|---|:---:|:---:|
| Precision | **0.857** | 0.837 |
| Recall | 0.858 | **0.876** |
| mAP@50 | 0.869 | **0.881** |
| mAP@50-95 | 0.643 | **0.656** |

<p align="center"><img src="assets/sahi_comparison.png" width="600" alt="YOLO vs SAHI on the test set"></p>

**Take-away:** SAHI finds more people (recall +1.8 points) and raises mAP, at the cost of slightly more false positives (precision −2.0 points).

> ⚠️ Speed note: in my run, plain YOLO took 396 s and SAHI 218 s for the 2,043 images (5.2 vs 9.4 images/s), on 2× Tesla T4 with the plain run going first. SAHI normally costs *more* time, so treat these timings as indicative only; I did not repeat the run to check warm-up effects. Full numbers are in [`results/test_set_yolo_vs_sahi.csv`](results/test_set_yolo_vs_sahi.csv).

### Model comparison during development

I compared several models on the **validation set** (best-recall epoch of each run):

| Model | Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|
| YOLOv8 P2 (860) | 29 | 0.860 | 0.797 | 0.843 | 0.587 |
| YOLOv8 P2 (1024) | 29 | 0.870 | 0.803 | 0.851 | 0.600 |
| YOLOv8 (860) | 30 | 0.878 | 0.811 | 0.857 | 0.612 |
| **YOLO26s (960)** ← *released model* | 30 | 0.883 | 0.833 | 0.878 | 0.639 |
| YOLO26s (1024) | 29 | 0.883 | 0.836 | 0.881 | 0.649 |
| YOLO26s (960, 50 epochs) | 49 | 0.887 | 0.839 | 0.884 | 0.650 |

<p align="center"><img src="assets/model_comparison.png" width="700" alt="Model comparison"></p>

YOLO26s clearly beats YOLOv8 and the P2-head variants. More epochs or a bigger image size give only small gains (≈ +0.3–1 point mAP) for much longer training time, so the 960 px / 30 epoch model is the one released here.

---

## 🗂️ Dataset

[**C2A dataset**](https://www.kaggle.com/datasets/rgbnihal/c2a-dataset), one class: `person`, YOLO label format.

| Split | Images |
|---|---|
| Train | 6,129 |
| Test | 2,043 |

Findings from the exploratory analysis of the training split:

- **215,821** bounding boxes, **35.2** people per image on average (min 17, max 233).
- The data is skewed: most images have 20–45 people, a few are extremely dense.
- Boxes are tiny: average normalized area is **0.0016**.
- Object centers are slightly biased toward the image center.
- No missing labels, corrupted images or invalid boxes were found.

The dataset is **not** included in this repo (it is large). Download it from Kaggle and point `configs/data.yaml` to it.

---

## ⚙️ Installation

You need Python 3.10 or newer. A GPU is strongly recommended for training, but not required for `predict`.

```bash
# 1. Get the code
git clone https://github.com/YOUR_GITHUB_USERNAME/uav-human-detection.git
cd uav-human-detection

# 2. (Recommended) create a clean environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> For GPU support, install PyTorch first using the command from <https://pytorch.org/get-started/locally/>, then run step 3.

---

## 🚀 Usage

### 1. Detect people in your own images (quickest start)

```bash
# Plain YOLO
python predict.py --source path/to/image_or_folder --weights models/best.pt

# With SAHI (better for very small people, slower)
python predict.py --source path/to/image_or_folder --weights models/best.pt --sahi
```

Output images with green boxes and a people count are saved in `predictions/`.

### 2. Explore the dataset (optional)

Download C2A and set `path:` in `configs/data.yaml`, then:

```bash
python eda.py --data configs/data.yaml --split train
```

This checks for missing/corrupted/invalid files, prints statistics and saves plots to `assets/eda/`.

### 3. Train from scratch

```bash
python train.py --data configs/data.yaml --epochs 30 --imgsz 960 --batch 16
```

Use `--device 0,1` for two GPUs or `--device cpu` for CPU. The base weights `yolo26s.pt` are downloaded automatically. Results land in `runs/C2A_yolo26s/Yolo26s_960_baseline/`. Then plot the curves:

```bash
python plot_training.py runs/C2A_yolo26s/Yolo26s_960_baseline/results.csv
```

### 4. Reproduce the YOLO vs SAHI comparison

```bash
python evaluate.py --data configs/data.yaml --weights models/best.pt --split test
```

This prints a table and saves `results/evaluation_results.csv` and `results/experiment_config.json`. Add `--no-sahi` to evaluate plain YOLO only.

---

## 🔧 Training settings

| Setting | Value |
|---|---|
| Model | YOLO26s (pretrained) |
| Image size | 960 |
| Epochs | 30 |
| Batch size | 16 |
| Seed | 42 |
| Hardware | 2× Tesla T4 (Kaggle) |
| Other | Ultralytics defaults (mosaic, HSV and flip augmentations, auto optimizer) |

---

## ⚠️ Limitations

- Trained on a single dataset (C2A); it may not transfer to very different altitudes, cameras or weather.
- One class (`person`) only.
- SAHI trades a little precision for recall.
- Single training run with one seed, so no confidence intervals.

---

## 🙏 Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [SAHI](https://github.com/obss/sahi)
- C2A dataset on [Kaggle](https://www.kaggle.com/datasets/rgbnihal/c2a-dataset)

## 📄 License

Released under the **AGPL-3.0** license (see `LICENSE`), matching the license of Ultralytics YOLO.

## 👤 Author

**Houman Rad**: [GitHub](https://github.com/Houman999) · [Kaggle](https://www.kaggle.com/manofnoego)
