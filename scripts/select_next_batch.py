"""Freeze fine-tuned model selection with explicit clean-image constraints."""

import hashlib
import json
import shutil
from pathlib import Path

from core.aoi_calibration import measured, search
from core.calibration import filter_predictions
from core.clean_evaluation import clean_metrics
from core.images import decode_image, png_bytes
from core.inference import YoloDetector
from core.verification import load_verifier, verify_predictions
from scripts.prepare_aoi import normal_crop


def predict_rows(model, records, tag):
    rows = []
    for i, row in enumerate(records):
        data = Path(row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Input changed")
        rows.append({**row, "predictions": model.predict(decode_image(data), raw=True)})
        if i % 256 == 0:
            print(f"{tag}: {i}/{len(records)}", flush=True)
    return rows


def flags(rows, thresholds):
    return clean_metrics(
        [{**r, "predictions": filter_predictions(r["predictions"], thresholds)} for r in rows]
    )


def main():
    output = Path("docs/next-batch-selection.json")
    if output.exists():
        raise RuntimeError("Selection already frozen")
    root = Path("data/aoi_next_batch")
    train_manifest = json.loads((root / "manifest.json").read_text())
    clean_path = Path("data/external/visa_clean/manifest.json")
    clean = json.loads(clean_path.read_text())
    old = json.loads(Path("data/aoi_verifier_v3/manifest.json").read_text())
    test = []
    (root / "test-proxies").mkdir(exist_ok=True)
    for i, row in enumerate(train_manifest["splits"]["test"]):
        test.append(row)
        crop = normal_crop(decode_image(Path(row["path"]).read_bytes()), row["all_truth"], row["sha256"])
        if crop is not None:
            data = png_bytes(crop)
            path = root / "test-proxies" / f"{i:04d}.png"
            path.write_bytes(data)
            test.append(
                {
                    "id": row["id"] + "-roi",
                    "path": str(path.resolve()),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "truth": [],
                    "kind": "roi_proxy",
                    "is_clean": False,
                    "group": row["group"],
                }
            )
    manifest = {
        "splits": {"val": old["splits"]["val"], "test": test},
        "clean": clean["splits"],
        "training_manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "clean_manifest_sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
        "protocol": train_manifest["protocol"],
        "reporting_policy": "Freeze one best feasible validation candidate even if its TP does not exceed baseline, report that validation failure explicitly, and compare once without tuning on test. Publish only when validation and fresh acceptance both pass.",
    }
    manifest_path = root / "evaluation-manifest.json"
    if manifest_path.exists():
        raise RuntimeError("Evaluation allocation already frozen")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    base_dir = Path("artifacts/models/aoi_next_batch_baseline")
    base_meta = json.loads((base_dir / "metadata.json").read_text())
    baseline = YoloDetector(base_dir)
    assert (
        hashlib.sha256((base_dir / "metadata.json").read_bytes()).hexdigest()
        == train_manifest["baseline_metadata_sha256"]
    )
    base_val = json.loads(Path(base_meta["validation_predictions_path"]).read_text())
    assert [(r["id"], r["sha256"]) for r in base_val] == [
        (r["id"], r["sha256"]) for r in manifest["splits"]["val"]
    ]
    base_metrics = measured(base_val, base_meta["class_thresholds"])
    base_clean = predict_rows(baseline, manifest["clean"]["val"], "Baseline clean development")
    base_clean_metrics = flags(base_clean, base_meta["class_thresholds"])
    cache = Path("artifacts/next_batch")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "baseline-clean-val.json").write_text(json.dumps(base_clean))
    scratch = Path("artifacts/models/aoi_next_batch_raw")
    scratch.mkdir()
    weights = Path("runs/aoi_next_batch/weights/best.pt")
    shutil.copy2(weights, scratch / "best.pt")
    raw_meta = {k: v for k, v in base_meta.items() if k != "verifier"}
    raw_meta.update(
        {
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "imgsz": 416,
            "confidence_threshold": 0.05,
            "class_thresholds": [0.05] * 5 + [1.0],
        }
    )
    (scratch / "metadata.json").write_text(json.dumps(raw_meta, indent=2))
    raw_model = YoloDetector(scratch)
    raw_val = predict_rows(raw_model, manifest["splits"]["val"], "Fine-tuned validation")
    raw_clean = predict_rows(raw_model, manifest["clean"]["val"], "Fine-tuned clean development")
    (cache / "val-raw.json").write_text(json.dumps(raw_val))
    (cache / "clean-val-raw.json").write_text(json.dumps(raw_clean))
    classifier = load_verifier(base_dir, base_meta["verifier"])
    verified = []
    verified_clean = []
    for source, destination in [(raw_val, verified), (raw_clean, verified_clean)]:
        for row in source:
            destination.append(
                {
                    **row,
                    "predictions": verify_predictions(
                        classifier, decode_image(Path(row["path"]).read_bytes()), row["predictions"]
                    ),
                }
            )
    (cache / "val-verified.json").write_text(json.dumps(verified))
    (cache / "clean-val-verified.json").write_text(json.dumps(verified_clean))
    trials = []
    eligible = []
    for factor in [0.8, 1.0]:
        for name, rows, clean_rows in [("raw", raw_val, raw_clean), ("verified", verified, verified_clean)]:
            thresholds, metrics = search(
                rows,
                base_metrics,
                factor=factor,
                clean_rows=clean_rows,
                clean_budget=base_clean_metrics["flagged_images"],
            )
            normal = flags(clean_rows, thresholds)
            trial = {
                "variant": name,
                "factor": factor,
                "thresholds": thresholds,
                "metrics": metrics,
                "external_clean": normal,
            }
            trials.append(trial)
            print(json.dumps(trial), flush=True)
            if metrics["tp"] > base_metrics["tp"]:
                eligible.append(trial)
        if eligible:
            break
    pool = eligible or trials
    winner = max(
        pool,
        key=lambda t: (
            t["metrics"]["tp"],
            -t["metrics"]["fp"],
            -t["metrics"]["fp_flagged_full_images"],
            -t["external_clean"]["flagged_images"],
        ),
    )
    target = Path("artifacts/models/aoi_next_batch")
    target.mkdir()
    shutil.copy2(weights, target / "best.pt")
    metadata = {
        **raw_meta,
        "class_thresholds": winner["thresholds"],
        "confidence_threshold": min(0.99, min(winner["thresholds"])),
        "operating_metrics": winner["metrics"],
        "selection_constraints_met": bool(eligible),
        "validation_sweep": {
            "trials": trials,
            "baseline": base_metrics,
            "external_clean_baseline": base_clean_metrics,
        },
        "selection": manifest["protocol"],
        "training_manifest_sha256": manifest["training_manifest_sha256"],
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_checkpoint": str(weights),
        "validation_predictions_path": str(
            cache / f"val-{'verified' if winner['variant'] == 'verified' else 'raw'}.json"
        ),
        "training_configuration": {
            "epochs": 2,
            "imgsz": 416,
            "batch": 8,
            "freeze": 5,
            "optimizer": "AdamW",
            "lr0": 0.00015,
            "warmup_epochs": 0.5,
        },
        "training_history_sha256": hashlib.sha256(Path("runs/aoi_next_batch/results.csv").read_bytes()).hexdigest(),
        "training_args_sha256": hashlib.sha256(Path("runs/aoi_next_batch/args.yaml").read_bytes()).hexdigest(),
        "initialization_sha256": base_meta["sha256"],
        "training_dataset_manifest_sha256": manifest["training_manifest_sha256"],
    }
    if winner["variant"] == "verified":
        for name in ["verifier.joblib", "verifier.json"]:
            shutil.copy2(base_dir / name, target / name)
        metadata["verifier"] = base_meta["verifier"]
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
    result = {
        "selected": winner,
        "validation_gain": bool(eligible),
        "trials": trials,
        "baseline": base_metrics,
        "external_clean_baseline": base_clean_metrics,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "candidate_metadata_sha256": hashlib.sha256((target / "metadata.json").read_bytes()).hexdigest(),
        "baseline_metadata_sha256": train_manifest["baseline_metadata_sha256"],
    }
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"selected": winner, "validation_gain": bool(eligible)}), flush=True)


if __name__ == "__main__":
    main()
