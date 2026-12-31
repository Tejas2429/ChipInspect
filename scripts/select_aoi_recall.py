"""Evaluate fixed inference-size candidates and select thresholds on validation only."""

import hashlib
import json
import shutil
from pathlib import Path

from core.aoi_calibration import GRID, measured, search
from core.images import decode_image
from core.inference import YoloDetector


def main():
    manifest_path = Path("data/aoi_recall_v2/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    output = Path("docs/aoi-recall-v2-selection.json")
    if output.exists():
        raise RuntimeError("Do not overwrite frozen model selection")
    baseline_path = Path("artifacts/models/aoi_before_recall_v2")
    baseline_metadata = json.loads((baseline_path / "metadata.json").read_text())
    assert (
        hashlib.sha256((baseline_path / "metadata.json").read_bytes()).hexdigest()
        == manifest["baseline_metadata_sha256"]
    )
    cache_root = Path("artifacts/aoi_recall_v2")
    cache_root.mkdir(parents=True, exist_ok=True)
    caches = {}
    for size in manifest["profiles"]:
        directory = Path(f"artifacts/models/aoi_recall_v2_{size}")
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(baseline_path / "best.pt", directory / "best.pt")
        metadata = {**baseline_metadata, "imgsz": size}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
        model = YoloDetector(directory)
        rows = []
        for index, record in enumerate(manifest["splits"]["val"]):
            data = Path(record["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == record["sha256"]
            rows.append({**record, "predictions": model.predict(decode_image(data), raw=True)})
            if index % 256 == 0:
                print(f"Validation size {size}: {index}/{len(manifest['splits']['val'])}", flush=True)
        (cache_root / f"val-{size}.json").write_text(json.dumps(rows))
        caches[size] = rows
    reference = measured(caches[320], baseline_metadata["class_thresholds"])
    trials = []
    for buffered in [True, False]:
        for size, rows in caches.items():
            thresholds, metrics = search(rows, reference, buffered=buffered)
            trial = {"imgsz": size, "thresholds": thresholds, "metrics": metrics, "buffered": buffered}
            trials.append(trial)
            print(json.dumps(trial), flush=True)
        eligible = [t for t in trials if t["buffered"] == buffered and t["metrics"]["tp"] > reference["tp"]]
        if eligible:
            break
    if not eligible:
        output.write_text(
            json.dumps(
                {
                    "status": "no validation improvement; fresh test remains unopened",
                    "reference": reference,
                    "trials": trials,
                },
                indent=2,
            )
        )
        raise RuntimeError("No validation recall gain within false-alarm budgets")
    winner = max(
        eligible,
        key=lambda t: (
            t["metrics"]["tp"],
            -t["metrics"]["fp"],
            -t["metrics"]["fp_flagged_full_images"],
            -t["imgsz"],
        ),
    )
    candidate = Path("artifacts/models/aoi_recall_v2")
    if candidate.exists():
        raise RuntimeError("Frozen candidate already exists")
    candidate.mkdir()
    shutil.copy2(baseline_path / "best.pt", candidate / "best.pt")
    metadata = {
        **baseline_metadata,
        "imgsz": winner["imgsz"],
        "confidence_threshold": min(0.99, min(winner["thresholds"])),
        "class_thresholds": winner["thresholds"],
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "training_dataset_manifest_sha256": baseline_metadata["dataset_manifest_sha256"],
        "validation_predictions_path": f"artifacts/aoi_recall_v2/val-{winner['imgsz']}.json",
        "operating_metrics": winner["metrics"],
        "selection": manifest["selection"],
        "validation_sweep": {"method": "per-class deterministic beam search", "grid": GRID, "trials": trials},
        "selection_constraints_met": True,
        "baseline_metadata_sha256": manifest["baseline_metadata_sha256"],
        "weight_training": "Unchanged eight-epoch AOI weights; inference resolution and class thresholds selected on validation only",
    }
    (candidate / "metadata.json").write_text(json.dumps(metadata, indent=2))
    selection = {
        "reference": reference,
        "trials": trials,
        "selected": winner,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "candidate_metadata_sha256": hashlib.sha256((candidate / "metadata.json").read_bytes()).hexdigest(),
        "status": "frozen before fresh inference",
    }
    output.write_text(json.dumps(selection, indent=2))
    print(json.dumps({"selected": winner, "baseline": reference}), flush=True)


if __name__ == "__main__":
    main()
