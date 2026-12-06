#!/usr/bin/env python3
"""
Compare plain YOLO26s with YOLO26s + SAHI on a dataset split.

    python evaluate.py --data configs/data.yaml --weights models/best.pt --split test
    python evaluate.py --no-sahi          # plain YOLO only
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision

from utils import (default_device, list_images, load_gt, load_split_dirs,
                   match_predictions, sahi_device, set_seed)


def make_predictors(args):
    """Return two functions: image -> (boxes, scores). One plain, one with SAHI."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    from ultralytics import YOLO

    yolo = YOLO(args.weights)
    sahi_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.weights,
        confidence_threshold=0.001, image_size=args.imgsz, device=sahi_device(args.device))

    def plain(img: Path):
        r = yolo.predict(str(img), imgsz=args.imgsz, conf=0.001, iou=0.6,
                         device=args.device, verbose=False)[0]
        if len(r.boxes) == 0:
            return torch.empty((0, 4)), torch.empty((0,))
        return r.boxes.xyxy.cpu().float(), r.boxes.conf.cpu().float()

    def sliced(img: Path):
        r = get_sliced_prediction(
            str(img), sahi_model,
            slice_height=args.slice, slice_width=args.slice,
            overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
            perform_standard_pred=True, verbose=0)
        objs = r.object_prediction_list
        if not objs:
            return torch.empty((0, 4)), torch.empty((0,))
        boxes = torch.tensor([[o.bbox.minx, o.bbox.miny, o.bbox.maxx, o.bbox.maxy] for o in objs])
        scores = torch.tensor([o.score.value for o in objs])
        return boxes.float(), scores.float()

    return plain, sliced


def evaluate_one(name, predictor, images, labels_dir, conf, iou_thr):
    metric = MeanAveragePrecision(box_format="xyxy", max_detection_thresholds=[1, 10, 100])
    tp = fp = fn = 0
    print(f"\nRunning: {name} ({len(images)} images)")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for n, img in enumerate(images, 1):
        gt = load_gt(img, labels_dir)
        pb, ps = predictor(img)
        metric.update(
            [{"boxes": pb, "scores": ps, "labels": torch.zeros(len(pb), dtype=torch.long)}],
            [{"boxes": gt, "labels": torch.zeros(len(gt), dtype=torch.long)}])
        a, b, c = match_predictions(pb, ps, gt, conf, iou_thr)
        tp, fp, fn = tp + a, fp + b, fn + c
        if n % 200 == 0:
            print(f"  {n}/{len(images)}")

    total = time.time() - start
    result = metric.compute()
    vram = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
    return {
        "Precision": tp / (tp + fp + 1e-9),
        "Recall": tp / (tp + fn + 1e-9),
        "mAP50": result["map_50"].item(),
        "mAP50-95": result["map"].item(),
        "Images/sec": len(images) / total,
        "Time(sec)": total,
        "VRAM(GB)": vram,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate YOLO vs YOLO+SAHI")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--slice", type=int, default=640, help="SAHI slice size in pixels")
    ap.add_argument("--overlap", type=float, default=0.2, help="SAHI slice overlap ratio")
    ap.add_argument("--conf", type=float, default=0.25, help="threshold for Precision/Recall")
    ap.add_argument("--iou-match", type=float, default=0.5)
    ap.add_argument("--no-sahi", action="store_true", help="only evaluate plain YOLO")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    set_seed(args.seed)
    images_dir, labels_dir = load_split_dirs(args.data, args.split)
    images = list_images(images_dir)
    assert images, f"No images found in {images_dir}"
    assert labels_dir.exists(), f"Labels folder not found: {labels_dir}"

    plain, sliced = make_predictors(args)
    results = {"YOLO26s": evaluate_one("YOLO26s", plain, images, labels_dir, args.conf, args.iou_match)}
    if not args.no_sahi:
        results[f"YOLO26s+SAHI_{args.slice}"] = evaluate_one(
            "YOLO26s + SAHI", sliced, images, labels_dir, args.conf, args.iou_match)

    table = pd.DataFrame(results).round(4)
    print("\nFinal results")
    print(table.to_string())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "evaluation_results.csv")
    with open(out / "experiment_config.json", "w") as f:
        json.dump(vars(args) | {"torch": torch.__version__}, f, indent=4, default=str)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
