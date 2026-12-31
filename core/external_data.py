"""DsPCBSD+ taxonomy adapter. Unmapped defects must never be relabeled as clean."""

import json
from pathlib import Path

import cv2
import numpy as np

COMMON_CLASSES = {"SH": 1, "SP": 3, "SC": 4, "OP": 0, "MB": 2}


def read_coco(root: Path):
    records = []
    for split in ["train", "val"]:
        data = json.loads((root / f"annotations/instances_{split}2017.json").read_text())
        categories = {c["id"]: c["name"] for c in data["categories"]}
        annotations = {}
        for annotation in data["annotations"]:
            annotations.setdefault(annotation["image_id"], []).append(annotation)
        for image in data["images"]:
            source = annotations.get(image["id"], [])
            shared, all_boxes = [], []
            for annotation in source:
                x, y, w, h = annotation["bbox"]
                box = [max(0, x), max(0, y), min(image["width"], x + w), min(image["height"], y + h)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError("Invalid external ground-truth box")
                name = categories[annotation["category_id"]]
                all_boxes.append({"native_class": name, "box": box})
                if name in COMMON_CLASSES:
                    shared.append({"class_id": COMMON_CLASSES[name], "box": box})
            path = root / f"{split}2017" / image["file_name"]
            records.append(
                {
                    "id": image["file_name"],
                    "path": str(path.resolve()),
                    "original_split": split,
                    "truth": shared,
                    "all_truth": all_boxes,
                    "is_clean": len(source) == 0,
                    "width": image["width"],
                    "height": image["height"],
                }
            )
    return records


def perceptual_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    thumbnail = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    coefficients = cv2.dct(thumbnail)[:8, :8].ravel()
    bits = coefficients > np.median(coefficients[1:])
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return value, thumbnail


def external_metrics(rows):
    from core.evaluation import match, summarize

    counts = dict(tp=0, fp=0, fn=0)
    clean, clean_flags, supported_images, unflagged = 0, 0, 0, 0
    unsupported_predictions = 0
    for row in rows:
        predictions = [p for p in row["predictions"] if p["class_id"] in COMMON_CLASSES.values()]
        unsupported_predictions += len(row["predictions"]) - len(predictions)
        for key, value in match(predictions, row["truth"]).items():
            counts[key] += value
        if row["is_clean"]:
            clean += 1
            clean_flags += bool(predictions)
        if row["truth"]:
            supported_images += 1
            unflagged += not predictions
    return {
        **summarize(counts),
        "images": len(rows),
        "shared_positive_images": supported_images,
        "verified_clean_images": clean,
        "clean_false_alarm_rate": clean_flags / clean if clean else None,
        "false_boxes_per_image": counts["fp"] / max(1, len(rows)),
        "shared_positive_unflagged_rate": unflagged / max(1, supported_images),
        "unscored_model_class_predictions": unsupported_predictions,
    }
