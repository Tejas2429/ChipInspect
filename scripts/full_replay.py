"""Select saved epochs by constrained recall and evaluate one frozen winner."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import yaml

from core.aoi_calibration import measured, search
from core.checkpoint_selection import qualifies, select_checkpoint
from core.images import decode_image
from core.inference import YoloDetector
from core.verification import load_verifier, verify_predictions
from scripts.prepare_full_replay import BASE, ROOT
from scripts.recover_aoi import digest, read, write_new
from scripts.select_next_batch import flags, predict_rows

CACHE = Path("artifacts/full_replay")
TARGET = Path("artifacts/models/aoi_full_replay")
RUN = Path("runs/aoi_full_replay")
SELECTION = Path("docs/full-replay-selection.json")
COMPARISON = Path("docs/full-replay-comparison.json")
CALIBRATION_GRID = [i / 1000 for i in range(50, 1000, 5)] + [1.0]


def verify_clean_manifest(path):
    manifest = read(path)
    new = manifest["splits"]["test"]
    if len(new) != 100 or any(
        r.get("kind") != "verified_clean"
        or r.get("is_clean") is not True
        or r["truth"]
        or not r.get("label_source")
        for r in new
    ):
        raise ValueError("Expected 100 source-normal final images, not proxies")
    for previous in Path("data/external").glob("visa*/manifest.json"):
        if previous.resolve() == path.resolve():
            continue
        old = [r for rows in read(previous)["splits"].values() for r in rows]
        if {r["id"] for r in new} & {r["id"] for r in old} or {r["sha256"] for r in new} & {
            r["sha256"] for r in old
        }:
            raise ValueError("Final normal cohort overlaps a previous experiment")
    for row in new:
        if digest(row["path"]) != row["sha256"]:
            raise ValueError("Final normal image changed")
    return manifest


def verify_training(manifest, only_epoch=None):
    if read("docs/full-replay-dataset-audit.json")["manifest_sha256"] != digest(ROOT / "manifest.json"):
        raise ValueError("Prepared manifest changed after audit")
    # A second audit checks decoded pixels, including differently encoded duplicates.
    audit = read("docs/full-replay-pixel-audit.json")
    if not audit["decoded_pixel_leakage_checked"] or not audit["group_disjoint"]:
        raise ValueError("Pixel/group leakage audit must pass before model selection")
    protocol = manifest["protocol"]
    if (
        digest(BASE / "metadata.json") != protocol["baseline_metadata_sha256"]
        or digest(BASE / "best.pt") != protocol["baseline_weights_sha256"]
    ):
        raise ValueError("Frozen reference bundle changed")
    config = protocol["configuration"]
    actual = yaml.safe_load((RUN / "args.yaml").read_text())
    for key in [
        "epochs",
        "imgsz",
        "batch",
        "freeze",
        "optimizer",
        "lr0",
        "warmup_epochs",
        "warmup_bias_lr",
        "save_period",
        "seed",
        "name",
    ]:
        if actual[key] != config[key]:
            raise ValueError(f"Training differs from precommitted configuration: {key}")
    with (RUN / "results.csv").open(newline="") as stream:
        completed = len(list(csv.DictReader(stream)))
        if only_epoch is None and completed != config["epochs"]:
            raise ValueError("Training is incomplete")
    if only_epoch is not None:
        if type(only_epoch) is not int or not 1 <= only_epoch <= config["epochs"] or completed < only_epoch:
            raise ValueError("Requested epoch has not completed")
        checkpoint = RUN / "weights" / f"epoch{only_epoch - 1}.pt"
        if not checkpoint.exists():
            raise ValueError("Requested checkpoint has not finished saving")
        return [checkpoint]
    checkpoints = [RUN / "weights" / f"epoch{i}.pt" for i in range(config["epochs"])]
    if not all(path.exists() for path in checkpoints):
        raise ValueError("Every epoch must be saved; AP-best alone cannot select operating recall")
    return checkpoints


def verified_rows(classifier, rows, verifier):
    return [
        {
            **row,
            "predictions": verify_predictions(
                classifier,
                decode_image(Path(row["path"]).read_bytes()),
                row["predictions"],
                detector_weight=verifier.get("detector_weight", 0.5),
                high_verifier_boost=verifier.get("high_verifier_boost"),
            ),
        }
        for row in rows
    ]


def cache_checkpoint(checkpoint, manifest, meta, classifier):
    name = checkpoint.stem
    directory = Path("artifacts/models") / f"aoi_full_replay_{name}_raw"
    stamp = CACHE / f"{name}-cache-integrity.json"
    key = {
        "checkpoint_sha256": digest(checkpoint),
        "manifest_sha256": digest(ROOT / "manifest.json"),
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "clean_development_manifest_sha256": digest("data/external/visa_clean/manifest.json"),
    }
    if stamp.exists():
        saved = read(stamp)
        if (
            saved["key"] != key
            or digest(directory / "metadata.json") != saved["raw_metadata_sha256"]
            or digest(directory / "best.pt") != key["checkpoint_sha256"]
        ):
            raise ValueError("Cached checkpoint belongs to a different frozen experiment")
        for path, expected in saved["files"].items():
            if not Path(path).resolve().is_relative_to(CACHE.resolve()) or digest(path) != expected:
                raise ValueError("Validation prediction cache changed")
    else:
        directory.mkdir(exist_ok=False)
        shutil.copy2(checkpoint, directory / "best.pt")
        raw_meta = {k: v for k, v in meta.items() if k != "verifier"}
        raw_meta.update(
            sha256=key["checkpoint_sha256"],
            imgsz=416,
            class_thresholds=[0.05] * 5 + [1.0],
            confidence_threshold=0.05,
            source_checkpoint=str(checkpoint),
            checkpoint_epoch=int(name.removeprefix("epoch")) + 1,
            training_dataset_manifest_sha256=key["manifest_sha256"],
            training_configuration=manifest["protocol"]["configuration"],
            initialization_sha256=meta["sha256"],
            training_args_sha256=digest(RUN / "args.yaml"),
            training_history_sha256=digest(RUN / "results.csv"),
        )
        write_new(directory / "metadata.json", raw_meta)
        detector = YoloDetector(directory)
        import torch

        torch.set_num_threads(2)
        raw_val = predict_rows(detector, manifest["splits"]["val"], name + " validation")
        clean_dev = read("data/external/visa_clean/manifest.json")["splits"]["val"]
        raw_clean = predict_rows(detector, clean_dev, name + " clean development")
        values = {
            f"{name}-raw-val.json": raw_val,
            f"{name}-raw-clean.json": raw_clean,
            f"{name}-verified-val.json": verified_rows(classifier, raw_val, meta["verifier"]),
            f"{name}-verified-clean.json": verified_rows(classifier, raw_clean, meta["verifier"]),
        }
        files = {}
        for filename, rows in values.items():
            path = CACHE / filename
            write_new(path, rows)
            files[str(path)] = digest(path)
        write_new(
            stamp, {"key": key, "files": files, "raw_metadata_sha256": digest(directory / "metadata.json")}
        )
    return directory


def cache_epoch(epoch):
    manifest = read(ROOT / "manifest.json")
    checkpoint = verify_training(manifest, only_epoch=epoch)[0]
    meta = read(BASE / "metadata.json")
    cache_checkpoint(checkpoint, manifest, meta, load_verifier(BASE, meta["verifier"]))
    print({"cached_epoch": epoch, "final_inputs_used": False}, flush=True)


def select():
    if SELECTION.exists() or TARGET.exists():
        raise RuntimeError("Checkpoint selection is already frozen")
    manifest = read(ROOT / "manifest.json")
    checkpoints = verify_training(manifest)
    clean_path = Path(manifest["clean_manifest"])
    verify_clean_manifest(clean_path)
    clean_dev = read("data/external/visa_clean/manifest.json")["splits"]["val"]
    meta = read(BASE / "metadata.json")
    baseline_rows = read(meta["validation_predictions_path"])

    def signature(rows):
        return [(r["id"], r["sha256"], r["truth"], r["kind"]) for r in rows]

    if signature(baseline_rows) != signature(manifest["splits"]["val"]):
        raise ValueError("Reference cache uses different validation inputs/labels")
    reference = measured(baseline_rows, meta["class_thresholds"])
    baseline_clean = read("artifacts/next_batch/baseline-clean-val.json")
    if signature(baseline_clean) != signature(clean_dev):
        raise ValueError("Reference clean-development cache differs from current inputs")
    clean_reference = flags(baseline_clean, meta["class_thresholds"])
    classifier = load_verifier(BASE, meta["verifier"])
    trials = []
    for checkpoint in checkpoints:
        name = checkpoint.stem
        directory = cache_checkpoint(checkpoint, manifest, meta, classifier)
        for profile in ["raw", "verified"]:
            candidate_id = name + "-" + profile
            val_path, clean_cache = CACHE / f"{candidate_id}-val.json", CACHE / f"{candidate_id}-clean.json"
            rows, clean_rows = read(val_path), read(clean_cache)
            thresholds, metrics = search(
                rows,
                reference,
                factor=0.8,
                clean_rows=clean_rows,
                clean_budget=clean_reference["flagged_images"],
                grid=CALIBRATION_GRID,
            )
            clean_metrics = flags(clean_rows, thresholds)
            trial = {
                "candidate_id": candidate_id,
                "epoch": int(name.removeprefix("epoch")) + 1,
                "profile": profile,
                "directory": str(directory),
                "checkpoint_sha256": digest(checkpoint),
                "thresholds": thresholds,
                "metrics": metrics,
                "clean": clean_metrics,
                "validation_predictions_path": str(val_path),
                "clean_predictions_path": str(clean_cache),
            }
            trial["qualified"] = qualifies(metrics, clean_metrics, reference, clean_reference, factor=0.8)
            trials.append(trial)
            print(
                {
                    "candidate": candidate_id,
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "qualified": trial["qualified"],
                },
                flush=True,
            )
    winner = select_checkpoint(trials, reference, clean_reference, factor=0.8)
    result = {
        "validation_gain": winner is not None,
        "selected": winner,
        "trials": trials,
        "baseline": reference,
        "baseline_clean": clean_reference,
        "manifest_sha256": digest(ROOT / "manifest.json"),
        "clean_manifest_sha256": digest(clean_path),
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "final_evaluation_allowed": winner is not None,
        "calibration_grid": CALIBRATION_GRID,
        "calibration_amendment_sha256": digest("docs/full-replay-calibration-amendment.json"),
        "selection_policy": "Highest TP with >=20% validation margin on false boxes/images, zero proxy flags, and no increase in external clean flags/boxes. AP-best is ignored. Final stays sealed if no candidate qualifies.",
    }
    if winner:
        shutil.copytree(winner["directory"], TARGET)
        metadata = read(TARGET / "metadata.json")
        if winner["profile"] == "verified":
            for filename in ["verifier.joblib", "verifier.json"]:
                shutil.copy2(BASE / filename, TARGET / filename)
            metadata["verifier"] = meta["verifier"]
        metadata.update(
            training_history_sha256=digest(RUN / "results.csv"),
            class_thresholds=winner["thresholds"],
            confidence_threshold=min(winner["thresholds"]),
            operating_metrics=winner["metrics"],
            validation_predictions_path=winner["validation_predictions_path"],
            validation_sweep={"checkpoint_trials": trials, "baseline": reference, "selected": winner},
            selection_constraints_met=True,
            recovery_operation="full_replay_constrained_checkpoint",
            recovery_selection_path=str(SELECTION),
            recovery_comparison_path=str(COMPARISON),
            dataset_manifest_sha256=digest(ROOT / "manifest.json"),
        )
        (TARGET / "metadata.json").write_text(json.dumps(metadata, indent=2))
        # Verify cache/inference parity on actual selected detections before freezing.
        installed = YoloDetector(TARGET)
        from core.calibration import filter_predictions

        examples = [
            r
            for r in read(winner["validation_predictions_path"])
            if filter_predictions(r["predictions"], installed.class_thresholds)
        ][:3]
        for row in examples:
            expected = filter_predictions(row["predictions"], installed.class_thresholds)
            actual = installed.predict(decode_image(Path(row["path"]).read_bytes()))
            if len(expected) != len(actual) or any(
                a["box"] != b["box"]
                or a["class_id"] != b["class_id"]
                or abs(a["confidence"] - b["confidence"]) > 1e-10
                for a, b in zip(actual, expected, strict=True)
            ):
                raise ValueError("Actual inference differs from selected cache")
        result["candidate_metadata_sha256"] = digest(TARGET / "metadata.json")
        result["parity_examples"] = len(examples)
    write_new(SELECTION, result)
    print(
        {
            "qualified": winner is not None,
            "selected": winner["candidate_id"] if winner else None,
            "final": "allowed" if winner else "kept sealed",
        },
        flush=True,
    )


def test():
    if COMPARISON.exists():
        raise RuntimeError("Final evaluation already completed; do not retune on final")
    selection = read(SELECTION)
    if not selection["validation_gain"] or not selection["final_evaluation_allowed"]:
        raise ValueError("No checkpoint passed validation limits; final data must remain sealed")
    if (
        digest(ROOT / "manifest.json") != selection["manifest_sha256"]
        or digest(BASE / "metadata.json") != selection["baseline_metadata_sha256"]
        or digest(TARGET / "metadata.json") != selection["candidate_metadata_sha256"]
    ):
        raise ValueError("Frozen experiment artifacts changed")
    manifest = read(ROOT / "manifest.json")
    if digest(manifest["clean_manifest"]) != selection["clean_manifest_sha256"]:
        raise ValueError("Final clean allocation changed")
    report = {}
    for name, directory in [("current", BASE), ("recovered", TARGET)]:
        model = YoloDetector(directory)
        rows = predict_rows(model, manifest["splits"]["test"], name + " final AOI")
        normals = predict_rows(
            model, read(manifest["clean_manifest"])["splits"]["test"], name + " final normal"
        )
        write_new(CACHE / f"fresh-{name}.json", rows)
        write_new(CACHE / f"fresh-clean-{name}.json", normals)
        report[name] = {
            "metrics": measured(rows, model.class_thresholds),
            "clean": flags(normals, model.class_thresholds),
            "model_version": model.version,
            "metadata_sha256": digest(directory / "metadata.json"),
        }
    old, new = report["current"], report["recovered"]
    report["accepted"] = qualifies(new["metrics"], new["clean"], old["metrics"], old["clean"], factor=1.0)
    report["selection_sha256"] = digest(SELECTION)
    write_new(COMPARISON, report)
    print(
        {
            "accepted": report["accepted"],
            "current_tp_fp": [old["metrics"]["tp"], old["metrics"]["fp"]],
            "new_tp_fp": [new["metrics"]["tp"], new["metrics"]["fp"]],
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["cache-epoch", "select", "test"])
    parser.add_argument("--epoch", type=int, help="One-based completed epoch for validation-only caching")
    args = parser.parse_args()
    if args.phase == "cache-epoch":
        if args.epoch is None:
            parser.error("cache-epoch requires --epoch")
        cache_epoch(args.epoch)
    else:
        globals()[args.phase]()
