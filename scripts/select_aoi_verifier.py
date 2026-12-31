"""Validation-only selection of AOI verifier thresholds under strict FP budgets."""

import hashlib
import json
import shutil
from pathlib import Path

from core.aoi_calibration import measured, search
from core.images import decode_image
from core.verification import load_verifier, verify_predictions


def main():
    target = Path("artifacts/models/aoi_verifier_v3")
    output = Path("docs/aoi-verifier-v3-selection.json")
    if output.exists() or (target / "metadata.json").exists():
        raise RuntimeError("Verifier selection is already frozen")
    manifest_path = Path("data/aoi_verifier_v3/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    baseline_dir = Path("artifacts/models/aoi_before_recall_v2")
    baseline = json.loads((baseline_dir / "metadata.json").read_text())
    verifier_meta = json.loads((target / "verifier.json").read_text())
    assert verifier_meta["fit_split"] == "train"
    classifier = load_verifier(target, verifier_meta)
    caches = {}
    cache_dir = Path("artifacts/aoi_verifier_v3")
    cache_dir.mkdir(parents=True, exist_ok=True)
    for size in [320, 416]:
        raw = json.loads(Path(f"artifacts/aoi_recall_v2/val-{size}.json").read_text())
        assert [(r["id"], r["sha256"]) for r in raw] == [
            (r["id"], r["sha256"]) for r in manifest["splits"]["val"]
        ]
        rows = []
        for index, row in enumerate(raw):
            image = decode_image(Path(row["path"]).read_bytes())
            rows.append({**row, "predictions": verify_predictions(classifier, image, row["predictions"])})
            if index % 256 == 0:
                print(f"Verify validation {size}: {index}/{len(raw)}", flush=True)
        (cache_dir / f"val-{size}.json").write_text(json.dumps(rows))
        caches[size] = rows
    reference = measured(
        json.loads(Path("artifacts/aoi_recall_v2/val-320.json").read_text()), baseline["class_thresholds"]
    )
    trials, eligible = [], []
    for factor in [0.5, 0.65, 0.8]:
        for size, rows in caches.items():
            thresholds, metrics = search(rows, reference, factor=factor)
            trial = {"imgsz": size, "thresholds": thresholds, "metrics": metrics, "factor": factor}
            trials.append(trial)
            if metrics["tp"] > reference["tp"]:
                eligible.append(trial)
            print(json.dumps(trial), flush=True)
        if eligible:
            break
    if not eligible:
        output.write_text(json.dumps({"accepted": False, "reference": reference, "trials": trials}, indent=2))
        raise RuntimeError("No verifier validation gain under fixed false-alarm budgets; final set unopened")
    winner = max(
        eligible,
        key=lambda t: (
            t["metrics"]["tp"],
            -t["metrics"]["fp"],
            -t["metrics"]["fp_flagged_full_images"],
            -t["imgsz"],
        ),
    )
    shutil.copy2(baseline_dir / "best.pt", target / "best.pt")
    metadata = {
        **baseline,
        "imgsz": winner["imgsz"],
        "confidence_threshold": min(winner["thresholds"]),
        "class_thresholds": winner["thresholds"],
        "verifier": verifier_meta,
        "operating_metrics": winner["metrics"],
        "validation_predictions_path": f"artifacts/aoi_verifier_v3/val-{winner['imgsz']}.json",
        "training_dataset_manifest_sha256": baseline["dataset_manifest_sha256"],
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "selection_constraints_met": True,
        "validation_sweep": {"trials": trials, "method": "AOI verifier and class-specific thresholds"},
        "selection": manifest["protocol"],
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
    result = {
        "reference": reference,
        "selected": winner,
        "trials": trials,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "candidate_metadata_sha256": hashlib.sha256((target / "metadata.json").read_bytes()).hexdigest(),
        "accepted": True,
    }
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"selected": winner, "reference": reference}), flush=True)


if __name__ == "__main__":
    main()
