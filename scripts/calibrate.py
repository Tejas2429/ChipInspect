"""Choose confidence using validation F2 and normal false alarms; no test-based threshold search."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from core.batched_prediction import bounded_predictions
from core.dataset import CLASSES
from core.evaluation import labels_to_boxes, match, select_operating_threshold, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pcb"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/pcb"))
    parser.add_argument("--max-normal-fpr", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(args.weights))
    if list(model.names.values()) != CLASSES:
        raise ValueError("Only a trained six-class PCB checkpoint can be installed")
    images = sorted((args.data / "images/val").glob("*.jpg"))
    if not images:
        raise ValueError("Validation images are missing")
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    counts = {value: Counter(tp=0, fp=0, fn=0) for value in thresholds}
    normal_flags = Counter()
    normal_images = 0
    for result in bounded_predictions(
        model,
        [str(p) for p in images],
        batch=args.batch,
        imgsz=args.imgsz,
        conf=0.01,
        device="cpu",
        verbose=False,
    ):
        truth = labels_to_boxes(
            args.data / "labels/val" / (Path(result.path).stem + ".txt"),
            result.orig_shape[1],
            result.orig_shape[0],
        )
        predictions = [
            {"box": b.xyxy[0].tolist(), "class_id": int(b.cls.item()), "confidence": float(b.conf.item())}
            for b in result.boxes
        ]
        normal_images += not truth
        for threshold in thresholds:
            selected = [p for p in predictions if p["confidence"] >= threshold]
            counts[threshold].update(match(selected, truth))
            normal_flags[threshold] += bool(selected) and not truth
    results = {str(t): summarize(c) for t, c in counts.items()}
    for threshold in thresholds:
        results[str(threshold)]["normal_false_reject_rate"] = normal_flags[threshold] / max(1, normal_images)
    best, target_met = select_operating_threshold(results, normal_images, args.max_normal_fpr)
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.weights, args.output / "best.pt")
    metadata = {
        "trained_for_pcb": True,
        "classes": CLASSES,
        "imgsz": args.imgsz,
        "sha256": hashlib.sha256((args.output / "best.pt").read_bytes()).hexdigest(),
        "confidence_threshold": best,
        "selection": "Maximum class-aware validation F2 subject to normal validation false-reject target, when normal examples exist",
        "normal_validation_images": normal_images,
        "normal_false_reject_target": args.max_normal_fpr,
        "normal_false_reject_target_met": target_met,
        "validation_images": len(images),
        "validation_sweep": results,
        "source_checkpoint": str(args.weights),
        "limitations": "Research PCB scans only. Not a product acceptance certificate.",
    }
    metadata["dataset_manifest_sha256"] = hashlib.sha256(
        (args.data / "manifest.json").read_bytes()
    ).hexdigest()
    metadata["runtime"] = {"torch": torch.__version__, "ultralytics": ultralytics.__version__}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(
        json.dumps(
            {"threshold": best, "validation": results[str(best)], "output": str(args.output)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
