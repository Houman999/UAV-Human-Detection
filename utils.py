"""Shared helper functions used by eda.py, train.py, evaluate.py and predict.py."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def set_seed(seed: int = 42) -> None:
    """Make runs repeatable."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def default_device() -> str:
    """'0' (first GPU) if a GPU exists, otherwise 'cpu'."""
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def sahi_device(device: str) -> str:
    """SAHI wants 'cpu' or 'cuda:0' instead of '0'."""
    return device if device == "cpu" else f"cuda:{device.split(',')[0]}"


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load_split_dirs(data_yaml: str | Path, split: str) -> tuple[Path, Path]:
    """Return (images_dir, labels_dir) for 'train', 'val' or 'test' from data.yaml."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = Path(cfg.get("path", "."))
    images = Path(cfg[split])
    if not images.is_absolute():
        images = base / images
    labels = images.parent / "labels"  # .../split/images -> .../split/labels
    return images, labels


def read_label_file(label_path: Path) -> list[list[float]]:
    """Return rows [class, x_center, y_center, width, height] (all normalized)."""
    rows = []
    with open(label_path) as f:
        for line in f:
            if line.strip():
                rows.append([float(v) for v in line.split()[:5]])
    return rows


def load_gt(img_path: Path, labels_dir: Path):
    """Ground-truth boxes of one image as a pixel (x1, y1, x2, y2) tensor."""
    import torch
    from PIL import Image

    label_path = labels_dir / f"{img_path.stem}.txt"
    boxes = []
    if label_path.exists():
        for _, x, y, w, h in read_label_file(label_path):
            boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    if not boxes:
        return torch.empty((0, 4))
    with Image.open(img_path) as im:
        width, height = im.size
    boxes = torch.tensor(boxes)
    boxes[:, [0, 2]] *= width
    boxes[:, [1, 3]] *= height
    return boxes.float()


def match_predictions(pred_boxes, pred_scores, gt_boxes, conf: float, iou_thr: float):
    """Count true positives / false positives / false negatives for one image."""
    import torch
    from torchvision.ops import box_iou

    keep = pred_scores >= conf
    pred_boxes, pred_scores = pred_boxes[keep], pred_scores[keep]
    if len(pred_scores) > 0:
        pred_boxes = pred_boxes[torch.argsort(pred_scores, descending=True)]

    tp = fp = 0
    matched: set[int] = set()
    if len(pred_boxes) > 0 and len(gt_boxes) > 0:
        ious = box_iou(pred_boxes, gt_boxes)
        for i in range(len(pred_boxes)):
            row = ious[i].clone()
            for m in matched:
                row[m] = 0
            j = row.argmax().item()
            if row[j] >= iou_thr:
                tp += 1
                matched.add(j)
            else:
                fp += 1
    else:
        fp = len(pred_boxes)
    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn
