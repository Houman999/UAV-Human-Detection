#!/usr/bin/env python3
"""
Train YOLO26s on the C2A dataset.

    python train.py --data configs/data.yaml --epochs 30 --imgsz 960 --batch 16
    python train.py --device 0,1      # two GPUs
"""
import argparse

from ultralytics import YOLO

from utils import default_device, set_seed


def main():
    ap = argparse.ArgumentParser(description="Train YOLO26s")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--model", default="yolo26s.pt", help="starting weights (downloaded automatically)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default="runs/C2A_yolo26s")
    ap.add_argument("--name", default="Yolo26s_960_baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=default_device(), help="'0', '0,1' or 'cpu'")
    args = ap.parse_args()

    set_seed(args.seed)
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        pretrained=True,
        seed=args.seed,
        device=args.device,
        verbose=True,
    )
    print(f"\nDone. Best weights: {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
