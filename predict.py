#!/usr/bin/env python3
"""
Detect people in your own images and save pictures with boxes and a people count.

    python predict.py --source my_image.jpg
    python predict.py --source my_folder/ --sahi
"""
import argparse
from pathlib import Path

import cv2

from utils import default_device, list_images, sahi_device


def main():
    ap = argparse.ArgumentParser(description="Detect people in images")
    ap.add_argument("--source", required=True, help="an image file or a folder of images")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--sahi", action="store_true", help="use SAHI slicing (better for tiny people, slower)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default="predictions")
    args = ap.parse_args()

    src = Path(args.source)
    images = [src] if src.is_file() else list_images(src)
    assert images, f"No images found at {src}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.sahi:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction

        model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=args.weights,
            confidence_threshold=args.conf, image_size=args.imgsz,
            device=sahi_device(args.device))
    else:
        from ultralytics import YOLO

        model = YOLO(args.weights)

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Skipping unreadable file: {img_path}")
            continue

        if args.sahi:
            res = get_sliced_prediction(
                str(img_path), model, slice_height=args.slice, slice_width=args.slice,
                overlap_height_ratio=args.overlap, overlap_width_ratio=args.overlap,
                perform_standard_pred=True, verbose=0)
            boxes = [(int(o.bbox.minx), int(o.bbox.miny), int(o.bbox.maxx), int(o.bbox.maxy))
                     for o in res.object_prediction_list]
        else:
            r = model.predict(str(img_path), imgsz=args.imgsz, conf=args.conf,
                              device=args.device, verbose=False)[0]
            boxes = [tuple(map(int, b)) for b in r.boxes.xyxy.cpu().tolist()]

        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"People: {len(boxes)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 0, 255), 3)
        save_to = out / f"{img_path.stem}_pred.jpg"
        cv2.imwrite(str(save_to), image)
        print(f"{img_path.name}: {len(boxes)} people -> {save_to}")


if __name__ == "__main__":
    main()
