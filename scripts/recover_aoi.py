"""Diagnose and recover the AOI regression without selecting on final-test data."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from core.aoi_calibration import measured, search
from core.checkpoint_recovery import recover_state
from core.images import decode_image, png_bytes
from core.inference import YoloDetector
from core.verification import load_verifier, verify_predictions
from scripts.prepare_aoi import normal_crop
from scripts.select_next_batch import flags, predict_rows

ROOT = Path("data/aoi_recovery")
CACHE = Path("artifacts/aoi_recovery")
BASE = Path("artifacts/models/aoi_next_batch_baseline")
MODES = ["restore_bn", "restore_backbone_bn", "blend_quarter"]
ALL_MODES = MODES + ["corrected_warmup", "refreshed_verifier"]


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(value, file, indent=2)


def prepare():
    if (ROOT / "manifest.json").exists():
        raise RuntimeError("Fresh allocation already frozen")
    source = read("data/external/dspcbsd/manifest.json")
    used = set()
    prior = {}
    for path in Path("data").glob("aoi*/manifest.json"):
        if path.parent == ROOT:
            continue
        prior[str(path)] = digest(path)
        for rows in read(path).get("splits", {}).values():
            used.update(r["group"] for r in rows)
    used.update(r["group"] for rows in source["selected"].values() for r in rows)
    fresh = [r for r in source["partitions"]["adaptation"] if r["group"] not in used]
    assert len(fresh) >= 400
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "proxies").mkdir(exist_ok=True)
    test = []
    for index, row in enumerate(fresh):
        assert digest(row["path"]) == row["sha256"]
        test.append({**row, "kind": "full"})
        crop = normal_crop(decode_image(Path(row["path"]).read_bytes()), row["all_truth"], row["sha256"])
        if crop is not None:
            data = png_bytes(crop)
            path = ROOT / "proxies" / f"{index:04d}.png"
            path.write_bytes(data)
            test.append(
                {
                    "id": row["id"] + "-roi",
                    "path": str(path.resolve()),
                    "sha256": digest(path),
                    "truth": [],
                    "kind": "roi_proxy",
                    "is_clean": False,
                    "group": row["group"],
                }
            )
    assert not {r["group"] for r in test} & used
    protocol = {
        "candidates": MODES,
        "operations": "Restore all BN buffers, restore backbone BN buffers (modules 0-9), or average 75% accepted / 25% fine-tuned floating tensors; keep accepted integer buffers. No new data fitting. Same frozen verifier.",
        "selection": "Use existing 1024-full/412-ROI validation and 100 VisA PCB1/2 development normals only. Search class thresholds at FP budget factors .65, .8, 1; stop at first factor with TP above accepted baseline. Require no increase in FP boxes, FP images, ROI flags or clean-development flags. Freeze exactly one winner before final inference. If none qualifies, report best feasible candidate as rejected.",
        "final_gate": "Higher TP and no increase in FP boxes, FP images, ROI flags, or new VisA normal flags. No final-set tuning. Keep current installed bundle if any gate fails.",
        "freshness": "All remaining never-used adaptation groups, excluding every prior AOI train/validation/test and original selected external tests. Same AOI collection, physical board identity unavailable. New VisA PCB3/4 images exclude the prior 200 images; external domain only.",
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "failed_weights_sha256": digest("runs/aoi_next_batch/weights/best.pt"),
        "prior_manifest_sha256": prior,
        "source_manifest_sha256": digest("data/external/dspcbsd/manifest.json"),
    }
    write_new(
        ROOT / "manifest.json",
        {
            "splits": {"val": read("data/aoi_verifier_v3/manifest.json")["splits"]["val"], "test": test},
            "protocol": protocol,
            "clean_manifest": "data/external/visa_recovery/manifest.json",
        },
    )
    write_new(
        "docs/aoi-recovery-protocol.json",
        {**protocol, "fresh_full_images": len(fresh), "roi_proxies": len(test) - len(fresh)},
    )
    print({"fresh_full": len(fresh), "proxies": len(test) - len(fresh)}, flush=True)


def variants():
    from ultralytics import YOLO

    manifest = read(ROOT / "manifest.json")
    assert digest(BASE / "metadata.json") == manifest["protocol"]["baseline_metadata_sha256"]
    assert digest("runs/aoi_next_batch/weights/best.pt") == manifest["protocol"]["failed_weights_sha256"]
    base = YOLO(str(BASE / "best.pt"))
    fine = YOLO("runs/aoi_next_batch/weights/best.pt")
    baseline, updated = base.model.state_dict(), fine.model.state_dict()
    bn = []
    for key, value in baseline.items():
        if "running_" in key:
            bn.append({"tensor": key, "mean_absolute_change": float((value - updated[key]).abs().mean())})
    counts = {}
    for name, path in [
        ("original", "data/aoi/manifest.json"),
        ("fine_tune", "data/aoi_next_batch/manifest.json"),
    ]:
        records = read(path)["splits"]["train"]
        boxes = [g for r in records for g in r["truth"]]
        counts[name] = {
            "images": len(records),
            "full": sum(r["kind"] == "full" for r in records),
            "roi": sum(r["kind"] == "roi_proxy" for r in records),
            "boxes_by_class": dict(Counter(g["class_id"] for g in boxes)),
            "mean_box_area": sum((g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1]) for g in boxes)
            / len(boxes),
        }
    write_new(
        "docs/aoi-recovery-checkpoint-diagnostics.json",
        {
            "bn_changes": bn,
            "training_distributions": counts,
            "note": "Associations are not causal attribution. Buffer-only validation ablations measure whether changed normalization explains the regression.",
        },
    )
    meta = read(BASE / "metadata.json")
    classifier = load_verifier(BASE, meta["verifier"])
    clean = read("data/external/visa_clean/manifest.json")["splits"]["val"]
    CACHE.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        output = Path("artifacts/models") / f"aoi_recovery_{mode}"
        output.mkdir(exist_ok=False)
        recovered = YOLO("runs/aoi_next_batch/weights/best.pt")
        recovered.model.load_state_dict(recover_state(baseline, updated, mode), strict=True)
        recovered.save(str(output / "best.pt"))
        metadata = {k: v for k, v in meta.items() if k != "verifier"}
        metadata.update(
            sha256=digest(output / "best.pt"),
            class_thresholds=[0.05] * 5 + [1.0],
            confidence_threshold=0.05,
            source_checkpoint="runs/aoi_next_batch/weights/best.pt",
            recovery_operation=mode,
            recovery_manifest_sha256=digest(ROOT / "manifest.json"),
        )
        write_new(output / "metadata.json", metadata)
        detector = YoloDetector(output)
        for label, records in [("val", manifest["splits"]["val"]), ("clean", clean)]:
            rows = predict_rows(detector, records, mode + " " + label)
            write_new(CACHE / f"{mode}-{label}-raw.json", rows)
            verified = [
                {
                    **r,
                    "predictions": verify_predictions(
                        classifier, decode_image(Path(r["path"]).read_bytes()), r["predictions"]
                    ),
                }
                for r in rows
            ]
            write_new(CACHE / f"{mode}-{label}.json", verified)
        print(mode + " cached", flush=True)


def select():
    if Path("docs/aoi-recovery-selection.json").exists():
        raise RuntimeError("Selection already frozen")
    manifest = read(ROOT / "manifest.json")
    meta = read(BASE / "metadata.json")
    rows = read(meta["validation_predictions_path"])
    assert [(r["id"], r["sha256"]) for r in rows] == [
        (r["id"], r["sha256"]) for r in manifest["splits"]["val"]
    ]
    reference = measured(rows, meta["class_thresholds"])
    clean_reference = flags(read("artifacts/next_batch/baseline-clean-val.json"), meta["class_thresholds"])
    trials, eligible = [], []
    for factor in [0.65, 0.8, 1.0]:
        for mode in ALL_MODES + read(CACHE / "fusion-candidates.json"):
            rows = read(CACHE / f"{mode}-val.json")
            clean = read(CACHE / f"{mode}-clean.json")
            thresholds, metrics = search(
                rows,
                reference,
                factor=factor,
                clean_rows=clean,
                clean_budget=clean_reference["flagged_images"],
            )
            trial = {
                "mode": mode,
                "factor": factor,
                "thresholds": thresholds,
                "metrics": metrics,
                "clean": flags(clean, thresholds),
            }
            trials.append(trial)
            print({"mode": mode, "factor": factor, "tp": metrics["tp"], "fp": metrics["fp"]}, flush=True)
            if metrics["tp"] > reference["tp"]:
                eligible.append(trial)
        if eligible:
            break
    winner = max(
        eligible or trials,
        key=lambda t: (t["metrics"]["tp"], -t["metrics"]["fp"], -t["metrics"]["fp_flagged_full_images"]),
    )
    target = Path("artifacts/models/aoi_recovery")
    shutil.copytree(Path("artifacts/models") / f"aoi_recovery_{winner['mode']}", target)
    metadata = read(target / "metadata.json")
    training_run = "aoi_recovery_warmup" if winner["mode"] == "corrected_warmup" else "aoi_next_batch"
    if winner["mode"] in MODES + ["corrected_warmup"]:
        for name in ["verifier.json", "verifier.joblib"]:
            shutil.copy2(BASE / name, target / name)
        metadata["verifier"] = meta["verifier"]
    metadata.update(
        class_thresholds=winner["thresholds"],
        confidence_threshold=min(winner["thresholds"]),
        operating_metrics=winner["metrics"],
        validation_predictions_path=str(CACHE / f"{winner['mode']}-val.json"),
        selection_constraints_met=bool(eligible),
        recovery_selection_path="docs/aoi-recovery-selection.json",
        recovery_comparison_path="docs/aoi-recovery-comparison.json",
        dataset_manifest_sha256=digest(ROOT / "manifest.json"),
        validation_sweep={"recovery_trials": trials, "baseline": reference, "selected": winner},
    )
    if winner["mode"] in MODES + ["corrected_warmup"]:
        metadata.update(
            training_history_sha256=digest(f"runs/{training_run}/results.csv"),
            training_args_sha256=digest(f"runs/{training_run}/args.yaml"),
            initialization_sha256=meta["sha256"],
            training_dataset_manifest_sha256=digest("data/aoi_next_batch/manifest.json"),
            training_configuration={
                "epochs": 2,
                "imgsz": 416,
                "batch": 8,
                "freeze": 5,
                "optimizer": "AdamW",
                "lr0": 0.00015,
                "warmup_epochs": 0.5,
                "warmup_bias_lr": 0.00015 if training_run == "aoi_recovery_warmup" else 0.1,
            },
        )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
    # A fresh normal cohort must be frozen before selection and any final inference.
    clean_manifest = Path(manifest["clean_manifest"])
    selection = {
        "selected": winner,
        "validation_gain": bool(eligible),
        "baseline": reference,
        "baseline_clean": clean_reference,
        "trials": trials,
        "candidate_metadata_sha256": digest(target / "metadata.json"),
        "manifest_sha256": digest(ROOT / "manifest.json"),
        "clean_manifest_sha256": digest(clean_manifest),
        "warmup_amendment_sha256": digest("docs/aoi-recovery-warmup-amendment.json"),
        "verifier_amendment_sha256": digest("docs/aoi-recovery-verifier-amendment.json"),
        "fusion_amendment_sha256": digest("docs/aoi-recovery-fusion-amendment.json"),
    }
    write_new("docs/aoi-recovery-selection.json", selection)


def test():
    if Path("docs/aoi-recovery-comparison.json").exists():
        raise RuntimeError("Final comparison already completed; do not retune or repeat")
    selection = read("docs/aoi-recovery-selection.json")
    manifest = read(ROOT / "manifest.json")
    assert digest(ROOT / "manifest.json") == selection["manifest_sha256"]
    assert digest(manifest["clean_manifest"]) == selection["clean_manifest_sha256"]
    assert digest(BASE / "metadata.json") == manifest["protocol"]["baseline_metadata_sha256"]
    assert digest("artifacts/models/aoi_recovery/metadata.json") == selection["candidate_metadata_sha256"]
    result = {}
    for name, directory in [("current", BASE), ("recovered", Path("artifacts/models/aoi_recovery"))]:
        model = YoloDetector(directory)
        rows = predict_rows(model, manifest["splits"]["test"], name + " fresh AOI")
        write_new(CACHE / f"fresh-{name}.json", rows)
        clean = predict_rows(model, read(manifest["clean_manifest"])["splits"]["test"], name + " fresh clean")
        write_new(CACHE / f"fresh-clean-{name}.json", clean)
        result[name] = {
            "metrics": measured(rows, model.class_thresholds),
            "clean": flags(clean, model.class_thresholds),
            "model_version": model.version,
            "metadata_sha256": digest(directory / "metadata.json"),
        }
    old, new = result["current"], result["recovered"]
    result["accepted"] = (
        selection["validation_gain"]
        and new["metrics"]["tp"] > old["metrics"]["tp"]
        and all(
            new["metrics"][k] <= old["metrics"][k]
            for k in ["fp", "fp_flagged_full_images", "roi_proxy_flags"]
        )
        and new["clean"]["flagged_images"] <= old["clean"]["flagged_images"]
        and new["clean"]["false_boxes"] <= old["clean"]["false_boxes"]
    )
    result["selection_sha256"] = digest("docs/aoi-recovery-selection.json")
    write_new("docs/aoi-recovery-comparison.json", result)
    print(
        {
            "accepted": result["accepted"],
            "current_tp_fp": [old["metrics"]["tp"], old["metrics"]["fp"]],
            "recovered_tp_fp": [new["metrics"]["tp"], new["metrics"]["fp"]],
        },
        flush=True,
    )


def trained():
    """Cache the matched training intervention without opening final data."""
    manifest = read(ROOT / "manifest.json")
    assert read("docs/aoi-recovery-warmup-amendment.json")["candidate"] == "corrected_warmup"
    output = Path("artifacts/models/aoi_recovery_corrected_warmup")
    output.mkdir(exist_ok=False)
    weights = Path("runs/aoi_recovery_warmup/weights/best.pt")
    shutil.copy2(weights, output / "best.pt")
    meta = read(BASE / "metadata.json")
    metadata = {k: v for k, v in meta.items() if k != "verifier"}
    metadata.update(
        sha256=digest(weights),
        class_thresholds=[0.05] * 5 + [1.0],
        confidence_threshold=0.05,
        source_checkpoint=str(weights),
        recovery_operation="corrected_warmup",
        recovery_manifest_sha256=digest(ROOT / "manifest.json"),
    )
    write_new(output / "metadata.json", metadata)
    detector = YoloDetector(output)
    classifier = load_verifier(BASE, meta["verifier"])
    for label, records in [
        ("val", manifest["splits"]["val"]),
        ("clean", read("data/external/visa_clean/manifest.json")["splits"]["val"]),
    ]:
        rows = predict_rows(detector, records, "corrected_warmup " + label)
        write_new(CACHE / f"corrected_warmup-{label}-raw.json", rows)
        verified = [
            {
                **r,
                "predictions": verify_predictions(
                    classifier, decode_image(Path(r["path"]).read_bytes()), r["predictions"]
                ),
            }
            for r in rows
        ]
        write_new(CACHE / f"corrected_warmup-{label}.json", verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "variants", "trained", "select", "test"])
    args = parser.parse_args()
    globals()[args.phase]()


if __name__ == "__main__":
    main()
