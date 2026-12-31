"""Audit fine-tune labels, score ranking, and the installed warmup implementation."""

import hashlib
import inspect
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from ultralytics.engine.trainer import BaseTrainer

from core.average_precision import average_precision
from core.dataset import CLASSES
from core.evaluation import iou, labels_to_boxes, match
from scripts.recover_aoi import ALL_MODES, BASE, CACHE, digest, read, write_new


def audit_labels():
    train = read("data/aoi_next_batch/manifest.json")
    config = yaml.safe_load(Path("data/aoi_next_batch/data.yaml").read_text())
    assert list(config["names"].values()) == CLASSES
    count, maximum_error = 0, 0.0
    for split in ["train", "val"]:
        paths = sorted((Path("data/aoi_next_batch/images") / split).glob("*"))
        assert len(paths) == len(train["splits"][split])
        for path, row in zip(paths, train["splits"][split], strict=True):
            assert digest(path) == row["sha256"]
            width, height = row.get("width", 96), row.get("height", 96)
            with Image.open(path) as image:
                assert image.size == (width, height), "Incorrect native image dimensions"
            labels = labels_to_boxes(
                Path("data/aoi_next_batch/labels") / split / (path.stem + ".txt"), width, height
            )
            assert len(labels) == len(row["truth"])
            for restored, original in zip(labels, row["truth"], strict=True):
                assert restored["class_id"] == original["class_id"]
                assert np.isfinite(restored["box"]).all()
                error = max(abs(a - b) for a, b in zip(restored["box"], original["box"], strict=True))
                maximum_error = max(maximum_error, error)
                assert error < 0.001
                count += 1
    return {
        "images": sum(len(train["splits"][s]) for s in ["train", "val"]),
        "boxes_checked": count,
        "maximum_roundtrip_error_pixels": maximum_error,
        "class_map_correct": True,
        "source_image_hashes_match": True,
    }


def main():
    label_audit = audit_labels()
    metadata = read(BASE / "metadata.json")
    sources = {
        "accepted": Path(metadata["validation_predictions_path"]),
        "failed": Path("artifacts/next_batch/val-verified.json"),
    }
    sources.update(
        {mode: CACHE / f"{mode}-val.json" for mode in ALL_MODES if (CACHE / f"{mode}-val.json").exists()}
    )
    summaries = {}
    for name, path in sources.items():
        rows = read(path)
        full = [r for r in rows if r["kind"] == "full"]
        raw = [
            {
                **r,
                "predictions": [
                    {**p, "confidence": p.get("detector_confidence", p["confidence"])}
                    for p in r["predictions"]
                ],
            }
            for r in full
        ]
        covered, scores, truth_count = 0, [], 0
        one_to_one = {"tp": 0, "fp": 0, "fn": 0}
        for row in raw:
            counts = match(row["predictions"], row["truth"])
            for key in one_to_one:
                one_to_one[key] += counts[key]
            for gt in row["truth"]:
                truth_count += 1
                correct = [
                    p
                    for p in row["predictions"]
                    if p["class_id"] == gt["class_id"] and iou(p["box"], gt["box"]) >= 0.5
                ]
                if correct:
                    covered += 1
                    scores.append(max(p["confidence"] for p in correct))
        summaries[name] = {
            "cache_sha256": digest(path),
            "gt": truth_count,
            "covered_gt_at_raw_floor": covered,
            "mean_best_correct_detector_score": float(np.mean(scores)) if scores else None,
            "one_to_one_raw_counts": one_to_one,
            "raw_average_precision": average_precision(raw, classes=5),
            "verified_average_precision": average_precision(full, classes=5),
        }
    trainer_source = inspect.getsource(BaseTrainer)
    write_new(
        "docs/aoi-regression-diagnosis.json",
        {
            "label_audit": label_audit,
            "validation": summaries,
            "warmup": {
                "failed_bias_start": 0.1,
                "requested_lr": 0.00015,
                "start_ratio": 0.1 / 0.00015,
                "fixed_bias_start": 0.00015,
                "trainer_source_sha256": hashlib.sha256(trainer_source.encode()).hexdigest(),
                "implementation_evidence": [
                    line.strip() for line in trainer_source.splitlines() if "warmup_bias_lr" in line
                ],
            },
            "limits": "Ranking/score changes and training-distribution differences are observed. Normalization ablations and matched warmup rerun test hypotheses; data resampling, short schedule, and frozen-verifier compatibility are not individually isolated. Confidence values are ranking scores, not calibrated probabilities.",
        },
    )
    print(
        {
            "labels_checked": label_audit["boxes_checked"],
            "max_error": label_audit["maximum_roundtrip_error_pixels"],
            "proposal_coverage": {k: v["covered_gt_at_raw_floor"] for k, v in summaries.items()},
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
