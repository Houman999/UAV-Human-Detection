#!/usr/bin/env python3
"""
Dataset checks + exploratory data analysis (EDA) for the C2A dataset.

    python eda.py --data configs/data.yaml --split train

Prints data-quality checks and statistics, and saves plots to assets/eda/.
"""
import argparse
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # save pictures, no window needed
import matplotlib.pyplot as plt
import numpy as np

from utils import list_images, load_split_dirs, read_label_file


def check_quality(images, labels_dir):
    """Missing pairs, unreadable images, empty/invalid label files."""
    image_stems = {p.stem for p in images}
    label_files = sorted(labels_dir.glob("*.txt"))
    label_stems = {p.stem for p in label_files}

    print(f"Images: {len(images)} | Label files: {len(label_files)}")
    print(f"Images without labels: {len(image_stems - label_stems)}")
    print(f"Labels without images: {len(label_stems - image_stems)}")

    corrupted = [p.name for p in images if cv2.imread(str(p)) is None]
    print(f"Corrupted images: {len(corrupted)}")

    empty, invalid = [], []
    for lf in label_files:
        rows = []
        try:
            rows = read_label_file(lf)
        except ValueError:
            invalid.append(lf.name)
            continue
        if not rows:
            empty.append(lf.name)
            continue
        for r in rows:
            cls, vals = r[0], r[1:]
            if len(r) != 5 or cls != 0 or not all(0 <= v <= 1 for v in vals):
                invalid.append(lf.name)
                break
    print(f"Empty label files: {len(empty)}")
    print(f"Invalid label files: {len(invalid)}")
    return label_files


def collect_stats(label_files):
    people_per_image, areas, cx, cy = [], [], [], []
    for lf in label_files:
        rows = read_label_file(lf)
        people_per_image.append(len(rows))
        for _, x, y, w, h in rows:
            areas.append(w * h)
            cx.append(x)
            cy.append(y)
    return np.array(people_per_image), np.array(areas), np.array(cx), np.array(cy)


def save_plots(people, areas, cx, cy, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(people, bins=40, color="#2a6fdb")
    plt.xlabel("People per image"); plt.ylabel("Number of images")
    plt.title("People per image distribution")
    plt.tight_layout(); plt.savefig(out / "people_per_image.png", dpi=150); plt.close()

    s = np.sort(people)
    plt.figure(figsize=(8, 5))
    plt.plot(s, np.arange(1, len(s) + 1) / len(s), linewidth=2)
    plt.xlabel("People per image"); plt.ylabel("CDF"); plt.grid(alpha=0.3)
    plt.title("Cumulative distribution of people per image")
    plt.tight_layout(); plt.savefig(out / "people_cdf.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(areas, bins=50, color="#f08c2e")
    plt.xlabel("Normalized box area (w × h)"); plt.ylabel("Number of boxes")
    plt.title("Bounding box area distribution")
    plt.tight_layout(); plt.savefig(out / "box_area.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 6))
    plt.hist2d(cx, cy, bins=40, cmap="viridis")
    plt.gca().invert_yaxis()
    plt.colorbar(label="Number of boxes")
    plt.xlabel("x center"); plt.ylabel("y center")
    plt.title("Object center distribution")
    plt.tight_layout(); plt.savefig(out / "center_heatmap.png", dpi=150); plt.close()


def save_sample(images, labels_dir, out: Path, n: int = 3, seed: int = 42):
    """Draw ground-truth boxes on a few random images."""
    random.seed(seed)
    for img_path in random.sample(images, min(n, len(images))):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        for _, x, y, bw, bh in read_label_file(labels_dir / f"{img_path.stem}.txt"):
            x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
            x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.imwrite(str(out / f"sample_{img_path.stem}.jpg"), image)


def main():
    ap = argparse.ArgumentParser(description="Dataset checks and EDA")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--out", default="assets/eda")
    ap.add_argument("--samples", type=int, default=3, help="how many example images to draw")
    args = ap.parse_args()

    images_dir, labels_dir = load_split_dirs(args.data, args.split)
    images = list_images(images_dir)
    assert images, f"No images found in {images_dir}"
    print(f"=== Split: {args.split} ===")

    label_files = check_quality(images, labels_dir)
    people, areas, cx, cy = collect_stats(label_files)

    print("\n=== Statistics ===")
    print(f"Total bounding boxes: {len(areas)}")
    print(f"People per image: mean {people.mean():.1f}, min {people.min()}, max {people.max()}")
    print(f"Mean normalized box area: {areas.mean():.6f}")

    out = Path(args.out)
    save_plots(people, areas, cx, cy, out)
    save_sample(images, labels_dir, out, n=args.samples)
    print(f"\nPlots saved to {out}/")


if __name__ == "__main__":
    main()
