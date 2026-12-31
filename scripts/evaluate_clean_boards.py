"""Standalone reproducible clean-image evaluation for a source-labeled manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from core.clean_evaluation import clean_metrics
from core.images import decode_image
from core.inference import YoloDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/external/visa_clean/manifest.json"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/models/aoi"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-coco", type=Path)
    parser.add_argument("--image-root", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Do not overwrite frozen clean evaluation")
    source = (
        json.loads(args.manifest.read_text())
        if args.reviewed_coco is None
        else {
            "policy": "Complete human visual-clean labels from reviewed COCO; identities self-reported, not electrical certification",
            "splits": {args.split: []},
        }
    )
    manifest_file = args.reviewed_coco or args.manifest
    if args.reviewed_coco:
        if not args.image_root:
            raise ValueError("Reviewed COCO requires --image-root")
        labels = json.loads(args.reviewed_coco.read_text())
        annotated = {a["image_id"] for a in labels["annotations"]}
        base = args.image_root.resolve()
        for image in labels["images"]:
            review = image.get("review", {})
            if not (
                image.get("is_verified_clean") is True
                and review.get("labels_complete") is True
                and review.get("clean_status") == "verified_clean"
                and review.get("verdict") != "uncertain"
            ):
                continue
            if image["id"] in annotated:
                raise ValueError("Clean COCO image has defect annotations")
            path = (base / image["file_name"]).resolve()
            if not path.is_relative_to(base):
                raise ValueError("Unsafe reviewed image path")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if image.get("export_image_sha256") and digest != image["export_image_sha256"]:
                raise ValueError("Reviewed image changed")
            source["splits"][args.split].append(
                {
                    "id": image["inspection_id"],
                    "path": str(path),
                    "sha256": digest,
                    "truth": [],
                    "kind": "verified_clean",
                    "is_clean": True,
                    "label_source": "complete human-reviewed visual-clean COCO",
                    "review_event_id": image.get("review_event_id"),
                }
            )
    model = YoloDetector(args.model)
    rows = []
    for row in source["splits"][args.split]:
        data = Path(row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Clean input changed")
        rows.append({**row, "predictions": model.predict(decode_image(data))})
    result = {
        "model_version": model.version,
        "manifest_sha256": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
        "split": args.split,
        "metrics": clean_metrics(rows),
        "dataset_policy": source.get("policy", ""),
    }
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
