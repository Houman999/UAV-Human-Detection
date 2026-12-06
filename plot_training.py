#!/usr/bin/env python3
"""
Plot training curves from the results.csv that Ultralytics writes during training.

    python plot_training.py runs/C2A_yolo26s/Yolo26s_960_baseline/results.csv
    python plot_training.py results.csv --out assets/training_curves.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, just save the picture
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="path to Ultralytics results.csv")
    ap.add_argument("--out", default="assets/training_curves.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "metrics/precision(B)": "Precision", "metrics/recall(B)": "Recall",
        "metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95"})

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    for col, style in [("train/box_loss", "-"), ("val/box_loss", "-"),
                       ("train/cls_loss", "--"), ("val/cls_loss", "--")]:
        ax[0, 0].plot(df["epoch"], df[col], style, linewidth=2, label=col)
    ax[0, 0].set(title="Train vs validation loss", xlabel="Epoch", ylabel="Loss")

    ax[0, 1].plot(df["epoch"], df["Precision"], linewidth=2, label="Precision")
    ax[0, 1].plot(df["epoch"], df["Recall"], linewidth=2, label="Recall")
    ax[0, 1].set(title="Precision / Recall", xlabel="Epoch", ylabel="Score")

    ax[1, 0].plot(df["epoch"], df["mAP50"], linewidth=2, label="mAP@50")
    ax[1, 0].plot(df["epoch"], df["mAP50-95"], linewidth=2, label="mAP@50-95")
    best = df["mAP50-95"].idxmax()
    ax[1, 0].scatter(df["epoch"][best], df["mAP50-95"][best], marker="X", s=120, zorder=5,
                     label=f"best mAP@50-95 (epoch {int(df['epoch'][best])})")
    ax[1, 0].set(title="Mean Average Precision", xlabel="Epoch", ylabel="mAP")

    for col in ["lr/pg0", "lr/pg1", "lr/pg2"]:
        if col in df:
            ax[1, 1].plot(df["epoch"], df[col], linewidth=2, label=col)
    ax[1, 1].set(title="Learning rate", xlabel="Epoch", ylabel="LR")

    for a in ax.flat:
        a.grid(alpha=0.25, linestyle="--")
        a.legend()
    fig.suptitle("YOLO26s training diagnostics", fontsize=18, fontweight="bold")
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
