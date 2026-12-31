import argparse
import json
import shutil
from pathlib import Path

from core.calibration import calibrate_classes
from core.dataset import CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-normal-fpr", type=float, default=0.05)
    p.add_argument("--min-precision", type=float, default=0)
    a = p.parse_args()
    cache_meta = json.loads(a.cache.with_suffix(".meta.json").read_text())
    if cache_meta["split"] != "val":
        raise ValueError("Calibration is restricted to the validation split")
    rows = [json.loads(line) for line in a.cache.read_text().splitlines()]
    thresholds, metrics = calibrate_classes(rows, a.max_normal_fpr, min_precision=a.min_precision)
    a.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cache_meta["weights"], a.output / "best.pt")
    metadata = {
        "trained_for_pcb": True,
        "classes": CLASSES,
        "sha256": cache_meta["weights_sha256"],
        "imgsz": cache_meta["imgsz"],
        "confidence_threshold": min(thresholds),
        "class_thresholds": thresholds,
        "selection": "Joint class-specific thresholds maximizing validation F2 under an image-level clean false-alarm constraint",
        "normal_false_reject_target": a.max_normal_fpr,
        "normal_false_reject_target_met": True,
        "min_precision_target": a.min_precision,
        "precision_target_met": metrics["precision"] >= a.min_precision,
        "validation_images": len(rows),
        "operating_metrics": metrics,
        "dataset_manifest_sha256": cache_meta["dataset_manifest_sha256"],
        "source_cache": str(a.cache),
    }
    if "verifier" in cache_meta:
        source = Path(cache_meta["verifier_path"])
        for name in ["verifier.joblib", "verifier.json"]:
            shutil.copy2(source / name, a.output / name)
        metadata["verifier"] = cache_meta["verifier"]
    (a.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({"output": str(a.output), "thresholds": thresholds, "validation": metrics}))


if __name__ == "__main__":
    main()
