"""Cache raw detections once; calibration never reads the test cache."""

import argparse
import hashlib
import json
from pathlib import Path

from core.batched_prediction import bounded_predictions
from core.evaluation import labels_to_boxes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/pcb_with_normals"))
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    weights = a.model / "best.pt" if a.model.is_dir() else a.model
    model = YOLO(str(weights))
    images = sorted((a.data / "images" / a.split).glob("*.jpg"))
    if not images:
        raise ValueError("No images found")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as stream:
        for result in bounded_predictions(
            model,
            [str(i) for i in images],
            imgsz=a.imgsz,
            conf=0.01,
            max_det=300,
            device="cpu",
            batch=a.batch,
            verbose=False,
        ):
            path = Path(result.path)
            truth = labels_to_boxes(
                a.data / "labels" / a.split / (path.stem + ".txt"), result.orig_shape[1], result.orig_shape[0]
            )
            predictions = [
                {
                    "class_id": int(b.cls.item()),
                    "confidence": float(b.conf.item()),
                    "box": [round(float(x), 2) for x in b.xyxy[0].tolist()],
                }
                for b in result.boxes
            ]
            stream.write(
                json.dumps(
                    {
                        "id": path.stem,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "truth": truth,
                        "predictions": predictions,
                    }
                )
                + "\n"
            )
    metadata = {
        "weights": str(weights.resolve()),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "imgsz": a.imgsz,
        "split": a.split,
        "images": len(images),
        "data": str(a.data.resolve()),
        "dataset_manifest_sha256": hashlib.sha256((a.data / "manifest.json").read_bytes()).hexdigest(),
    }
    a.output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"cached": len(images), "split": a.split, "imgsz": a.imgsz}))


if __name__ == "__main__":
    main()
