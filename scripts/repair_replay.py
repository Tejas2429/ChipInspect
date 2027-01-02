"""Repair localization verification; select on validation before one reserved final test."""

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from core.aoi_calibration import measured, search
from core.batched_prediction import bounded_predictions
from core.checkpoint_selection import qualifies, select_checkpoint
from core.evaluation import iou
from core.images import decode_image
from core.inference import YoloDetector
from core.verification import SCHEMA, SCHEMA_V2, load_verifier, patch_features, verify_predictions
from scripts.full_replay import (
    BASE,
    CALIBRATION_GRID,
    ROOT,
    cache_checkpoint,
    verify_clean_manifest,
    verify_training,
)
from scripts.recover_aoi import digest, read, write_new
from scripts.select_next_batch import flags, predict_rows

CACHE = Path("artifacts/replay_repair")
TARGET = Path("artifacts/models/aoi_replay_repair")
SOURCE = Path("artifacts/models/aoi_full_replay_epoch3_raw")
PROTOCOL = Path("docs/replay-repair-protocol.json")
SELECTION = Path("docs/replay-repair-selection.json")
COMPARISON = Path("docs/replay-repair-comparison.json")


def clipped(box, width, height):
    return [
        max(0, min(width, float(box[0]))),
        max(0, min(height, float(box[1]))),
        max(0, min(width, float(box[2]))),
        max(0, min(height, float(box[3]))),
    ]


def overlap(box, label, truth):
    return max((iou(box, g["box"]) for g in truth if g["class_id"] == label), default=0.0)


def train():
    manifest = read(ROOT / "manifest.json")
    if PROTOCOL.exists():
        raise RuntimeError("Repair training protocol already frozen")
    canonical = Path("artifacts/models/aoi/metadata.json")
    if digest(canonical) != digest(BASE / "metadata.json"):
        raise ValueError("Installed reference changed")
    training = manifest["splits"]["train"]
    excluded = {r["group"] for key in ["val", "test"] for r in manifest["splits"][key]}
    if excluded & {r["group"] for r in training}:
        raise ValueError("Train/evaluation group leakage")
    verify_clean_manifest(Path(manifest["clean_manifest"]))
    write_new(
        PROTOCOL,
        {
            "manifest_sha256": digest(ROOT / "manifest.json"),
            "baseline_metadata_sha256": digest(BASE / "metadata.json"),
            "source_checkpoint_sha256": digest(SOURCE / "best.pt"),
            "source_epoch": 4,
            "diagnosis": "Original gate required 20% fewer FP boxes/images, stricter than no increase. At equal validation budgets epoch4 + frozen verifier achieves 413 TP/43 FP versus accepted 409 TP/46 FP. 19/43 epoch4 false boxes are localization near misses, while the old verifier excluded IoU .25-.5 negatives.",
            "training": "On full-replay TRAIN only, mine epoch4 proposals. Positives: GT and small jitters with class-aware IoU>=.5, plus correctly located proposals. Negatives: proposals with IoU<.5 including near misses, up to 12 per image prioritized by near overlap/confidence; up to two shifted GT near misses; five center negatives per ROI. Fit fixed 160-tree ExtraTrees v1-context control and v2-context+core features, same hyperparameters and seed. No validation/final fitting.",
            "profiles": "Frozen original verifier, refreshed quality-v1, quality-v2; detector score weights .25/.5/.75 for each. Same fixed final-epoch YOLO checkpoint. Grid .005. Prefer 20%, then 10% validation FP-box/image margin; if neither yields TP gain, use exact no-increase budget. ALL require greater TP and no extra ROI/clean flags or clean boxes.",
            "final": "Freeze one winner and compare once on the existing 440-image reserved AOI cohort, 202 ROI proxies and existing 100 unseen VisA normals. Require greater TP with no increase in FP boxes, FP-affected images, ROI flags, or normal-image flags/boxes. Never tune on final. Keep current model if final fails.",
            "feature_schemas": [SCHEMA, SCHEMA_V2],
            "sample_limit": "No paid resources, local CPU. All prior failed experiments remain recorded.",
        },
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    model = YoloDetector(SOURCE)
    results = bounded_predictions(
        model.model,
        [r["path"] for r in training],
        batch=4,
        imgsz=416,
        conf=0.05,
        rect=False,
        device="cpu",
        verbose=False,
        max_det=300,
    )
    by_path = {str(Path(r["path"]).resolve()): r for r in training}
    features, labels, seen = [], [], set()
    near_count = 0
    rng = np.random.default_rng(42)

    def add(image, box, label, positive):
        features.append(patch_features(image, box, label, schema=SCHEMA_V2))
        labels.append(int(positive))

    for index, result in enumerate(results):
        path = str(Path(result.path).resolve())
        if path in seen:
            raise ValueError("Duplicate training image")
        seen.add(path)
        row = by_path[path]
        if digest(path) != row["sha256"]:
            raise ValueError("Training image changed")
        image = decode_image(Path(path).read_bytes())
        height, width = image.shape[:2]
        for gt in row["truth"]:
            original = np.asarray(gt["box"], dtype=float)
            for repeat in range(3):
                box = original.copy()
                if repeat:
                    dx, dy = rng.uniform(-0.08, 0.08, size=2) * [box[2] - box[0], box[3] - box[1]]
                    box += [dx, dy, dx, dy]
                box = clipped(box, width, height)
                if overlap(box, gt["class_id"], row["truth"]) >= 0.5:
                    add(image, box, gt["class_id"], True)
            for axis in [0, 1]:
                box = original.copy()
                shift = rng.choice([-1, 1]) * rng.uniform(0.4, 0.7) * (box[axis + 2] - box[axis])
                box[[axis, axis + 2]] += shift
                box = clipped(box, width, height)
                quality = overlap(box, gt["class_id"], row["truth"])
                if box[2] > box[0] and box[3] > box[1] and 0.15 <= quality < 0.5:
                    add(image, box, gt["class_id"], False)
                    near_count += 1
        if row["kind"] == "roi_proxy":
            for label in range(5):
                add(image, [24, 24, 72, 72], label, False)
        negatives = []
        for proposal in result.boxes:
            label = int(proposal.cls.item())
            if label >= 5:
                continue
            box = [round(float(v), 2) for v in proposal.xyxy[0].tolist()]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            quality = overlap(box, label, row["truth"])
            if quality >= 0.5:
                add(image, box, label, True)
            else:
                negatives.append((quality >= 0.25, float(proposal.conf.item()), quality, label, box))
        for _, _, quality, label, box in sorted(negatives, key=lambda n: (n[0], n[1]), reverse=True)[:12]:
            add(image, box, label, False)
            near_count += int(quality >= 0.25)
        if index % 1024 == 0:
            print(f"Train-only localization crops: {index}/{len(training)}", flush=True)
    if len(seen) != len(training):
        raise ValueError("Incomplete mining")
    matrix = np.stack(features)
    features.clear()
    target = np.asarray(labels, dtype=np.uint8)
    np.save(CACHE / "train-features-v2.npy", matrix)
    np.save(CACHE / "train-labels.npy", target)
    write_new(
        CACHE / "training-samples.json",
        {
            "images": len(training),
            "samples": len(labels),
            "positives": sum(labels),
            "negatives": len(labels) - sum(labels),
            "near_miss_negatives": near_count,
            "manifest_sha256": digest(ROOT / "manifest.json"),
            "source_weights_sha256": digest(SOURCE / "best.pt"),
        },
    )
    for name, schema, columns in [("quality_v1", SCHEMA, 592), ("quality_v2", SCHEMA_V2, 1180)]:
        classifier = ExtraTreesClassifier(
            n_estimators=160,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.65,
            class_weight="balanced",
            n_jobs=4,
            random_state=42,
        )
        classifier.fit(matrix[:, :columns], target)
        classifier._chipinspect_schema = schema
        directory = Path("artifacts/models") / ("aoi_replay_repair_" + name)
        shutil.copytree(SOURCE, directory)
        joblib.dump(classifier, directory / "verifier.joblib", compress=3)
        descriptor = {
            "schema": schema,
            "sha256": digest(directory / "verifier.joblib"),
            "fit_split": "train",
            "training_images": len(training),
            "training_samples": len(labels),
            "near_miss_negative_crops": near_count,
            "proposal_confidence": 0.05,
            "proposal_checkpoint_sha256": digest(SOURCE / "best.pt"),
            "dataset_manifest_sha256": digest(ROOT / "manifest.json"),
            "quality_target": "Correct class and IoU >= .5; near-miss proposals are negatives, not ignored",
            "score_rule": "sqrt(detector_confidence * verifier_probability); uncalibrated ranking score",
            "no_reference_at_inference": True,
        }
        metadata = read(directory / "metadata.json")
        metadata.update(
            verifier=descriptor, recovery_operation=name, recovery_protocol_sha256=digest(PROTOCOL)
        )
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
        write_new(directory / "verifier.json", descriptor)
        print(
            {"trained_verifier": name, "samples": len(labels), "near_miss_negatives": near_count}, flush=True
        )


def rescored(rows, weight):
    return [
        {
            **r,
            "predictions": [
                {
                    **p,
                    "confidence": float(np.sqrt(p["detector_confidence"] * p["verifier_score"]))
                    if weight == 0.5
                    else float(p["detector_confidence"] ** weight * p["verifier_score"] ** (1 - weight)),
                }
                for p in r["predictions"]
            ],
        }
        for r in rows
    ]


def clean_development():
    files = [
        ("data/external/visa_clean/manifest.json", "val", "artifacts/next_batch/baseline-clean-val.json"),
        ("data/external/visa_clean/manifest.json", "test", "artifacts/next_batch/fresh-clean-current.json"),
        (
            "data/external/visa_recovery/manifest.json",
            "test",
            "artifacts/aoi_recovery/fresh-clean-current.json",
        ),
        (
            "data/external/visa_conservative/manifest.json",
            "test",
            "artifacts/aoi_conservative/fresh-clean-current.json",
        ),
    ]
    normals, reference = [], []
    for manifest, split, cache in files:
        rows = read(manifest)["splits"][split]
        prior = read(cache)
        if [(r["id"], r["sha256"]) for r in rows] != [(r["id"], r["sha256"]) for r in prior]:
            raise ValueError("Historical clean cache differs from source allocation")
        normals.extend(rows)
        reference.extend(prior)
    if len({r["sha256"] for r in normals}) != len(normals):
        raise ValueError("Duplicate clean development images")
    reserved = read(read(ROOT / "manifest.json")["clean_manifest"])["splits"]["test"]
    if {r["sha256"] for r in normals} & {r["sha256"] for r in reserved}:
        raise ValueError("Clean development includes reserved final images")
    original = read("artifacts/full_replay/epoch3-raw-clean.json")
    raw_extra = predict_rows(YoloDetector(SOURCE), normals[100:], "Historical clean development")
    raw = original + raw_extra
    write_new(CACHE / "historical-clean-raw.json", raw)
    write_new(
        "docs/replay-repair-clean-amendment.json",
        {
            "protocol_sha256": digest(PROTOCOL),
            "policy": "Reclassify previously evaluated normal images as development only, explicitly retiring their former test status. Never use the reserved new normals. Keep original 100 PCB1/2 normals at zero flags; bound both flag images and false boxes across all 400 known normals at accepted baseline counts. No fitting on normal development images.",
            "images": len(normals),
            "source_cache_sha256": {c: digest(c) for _, _, c in files},
        },
    )
    return raw, reference


def select():
    if SELECTION.exists() or TARGET.exists():
        raise RuntimeError("Repair selection already frozen")
    protocol = read(PROTOCOL)
    manifest = read(ROOT / "manifest.json")
    if (
        digest(ROOT / "manifest.json") != protocol["manifest_sha256"]
        or digest(BASE / "metadata.json") != protocol["baseline_metadata_sha256"]
        or digest(SOURCE / "best.pt") != protocol["source_checkpoint_sha256"]
    ):
        raise ValueError("Frozen inputs changed")
    base_meta = read(BASE / "metadata.json")
    checkpoints = verify_training(manifest)
    # Reuse the existing integrity checks before trusting cached validation predictions.
    cache_checkpoint(checkpoints[-1], manifest, base_meta, load_verifier(BASE, base_meta["verifier"]))
    reference = measured(read(base_meta["validation_predictions_path"]), base_meta["class_thresholds"])
    clean_raw, clean_reference_rows = clean_development()
    clean_reference = flags(clean_reference_rows, base_meta["class_thresholds"])
    profiles = []
    for name in ["frozen", "quality_v1", "quality_v2"]:
        directory = BASE if name == "frozen" else Path("artifacts/models") / ("aoi_replay_repair_" + name)
        meta = read(directory / "metadata.json")
        classifier = load_verifier(directory, meta["verifier"])
        values = {}
        for split in ["val", "clean"]:
            raw = read(f"artifacts/full_replay/epoch3-raw-{split}.json") if split == "val" else clean_raw
            rows = [
                {
                    **r,
                    "predictions": verify_predictions(
                        classifier, decode_image(Path(r["path"]).read_bytes()), r["predictions"]
                    ),
                }
                for r in raw
            ]
            for weight in [0.25, 0.5, 0.75]:
                path = CACHE / f"{name}-{int(weight * 100)}-{split}.json"
                write_new(path, rescored(rows, weight))
                values[(weight, split)] = path
        for weight in [0.25, 0.5, 0.75]:
            profiles.append(
                {
                    "name": name,
                    "weight": weight,
                    "directory": str(directory),
                    "val": str(values[(weight, "val")]),
                    "clean": str(values[(weight, "clean")]),
                }
            )
    trials = []
    winner = None
    for factor in [0.8, 0.9, 1.0]:
        current = []
        for profile in profiles:
            rows, clean = read(profile["val"]), read(profile["clean"])
            thresholds, metrics = search(
                rows,
                reference,
                factor=factor,
                clean_rows=clean,
                clean_budget=clean_reference["flagged_images"],
                clean_box_budget=clean_reference["false_boxes"],
                protected_clean_rows=clean[:100],
                grid=CALIBRATION_GRID,
            )
            trial = {
                "candidate_id": f"{profile['name']}-{profile['weight']}-{factor}",
                "profile": profile,
                "factor": factor,
                "thresholds": thresholds,
                "metrics": metrics,
                "clean": flags(clean, thresholds),
            }
            trial["qualified"] = qualifies(metrics, trial["clean"], reference, clean_reference, factor=factor)
            trials.append(trial)
            current.append(trial)
            print(
                {
                    "candidate": trial["candidate_id"],
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "qualified": trial["qualified"],
                },
                flush=True,
            )
        winner = select_checkpoint(current, reference, clean_reference, factor=factor)
        if winner:
            break
    result = {
        "validation_gain": winner is not None,
        "selected": winner,
        "trials": trials,
        "baseline": reference,
        "baseline_clean": clean_reference,
        "manifest_sha256": digest(ROOT / "manifest.json"),
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "clean_manifest_sha256": digest(manifest["clean_manifest"]),
        "protocol_sha256": digest(PROTOCOL),
        "historical_clean_amendment_sha256": digest("docs/replay-repair-clean-amendment.json"),
    }
    if winner:
        shutil.copytree(SOURCE, TARGET)
        profile = winner["profile"]
        verifier_dir = Path(profile["directory"])
        for name in ["verifier.joblib", "verifier.json"]:
            shutil.copy2(verifier_dir / name, TARGET / name)
        descriptor = {
            **read(verifier_dir / "metadata.json")["verifier"],
            "detector_weight": profile["weight"],
            "score_rule": f"detector_confidence**{profile['weight']} * verifier_probability**{1 - profile['weight']}; uncalibrated ranking score",
        }
        metadata = read(TARGET / "metadata.json")
        metadata.update(
            verifier=descriptor,
            class_thresholds=winner["thresholds"],
            confidence_threshold=min(winner["thresholds"]),
            operating_metrics=winner["metrics"],
            validation_predictions_path=profile["val"],
            selection_constraints_met=True,
            validation_sweep={"baseline": reference, "selected": winner, "trials": trials},
            recovery_selection_path=str(SELECTION),
            recovery_comparison_path=str(COMPARISON),
            recovery_operation="localized_quality_repair",
        )
        (TARGET / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (TARGET / "verifier.json").write_text(json.dumps(descriptor, indent=2))
        model = YoloDetector(TARGET)
        from core.calibration import filter_predictions

        examples = [
            r for r in read(profile["val"]) if filter_predictions(r["predictions"], model.class_thresholds)
        ][:3]
        for r in examples:
            actual = model.predict(decode_image(Path(r["path"]).read_bytes()))
            expected = filter_predictions(r["predictions"], model.class_thresholds)
            if len(actual) != len(expected) or any(
                a["box"] != b["box"]
                or a["class_id"] != b["class_id"]
                or abs(a["confidence"] - b["confidence"]) > 1e-10
                for a, b in zip(actual, expected, strict=True)
            ):
                raise ValueError("Selected cache differs from actual inference")
        result["candidate_metadata_sha256"] = digest(TARGET / "metadata.json")
        result["parity_examples"] = len(examples)
    write_new(SELECTION, result)
    print(
        {"validation_gain": winner is not None, "winner": winner["candidate_id"] if winner else None},
        flush=True,
    )


def test():
    if COMPARISON.exists():
        raise RuntimeError("Reserved final already evaluated; no tuning on final")
    selection = read(SELECTION)
    if not selection["validation_gain"]:
        raise ValueError("No qualifying model; reserved data remain sealed")
    manifest = read(ROOT / "manifest.json")
    if (
        digest(ROOT / "manifest.json") != selection["manifest_sha256"]
        or digest(BASE / "metadata.json") != selection["baseline_metadata_sha256"]
        or digest(TARGET / "metadata.json") != selection["candidate_metadata_sha256"]
        or digest(manifest["clean_manifest"]) != selection["clean_manifest_sha256"]
    ):
        raise ValueError("Frozen selection changed")
    report = {}
    for name, directory in [("current", BASE), ("recovered", TARGET)]:
        model = YoloDetector(directory)
        rows = predict_rows(model, manifest["splits"]["test"], name + " reserved AOI")
        normals = predict_rows(
            model, read(manifest["clean_manifest"])["splits"]["test"], name + " reserved normals"
        )
        write_new(CACHE / f"final-{name}.json", rows)
        write_new(CACHE / f"final-clean-{name}.json", normals)
        report[name] = {
            "metrics": measured(rows, model.class_thresholds),
            "clean": flags(normals, model.class_thresholds),
            "model_version": model.version,
            "metadata_sha256": digest(directory / "metadata.json"),
        }
    old, new = report["current"], report["recovered"]
    report["accepted"] = qualifies(new["metrics"], new["clean"], old["metrics"], old["clean"], factor=1.0)
    report["selection_sha256"] = digest(SELECTION)
    report["reserved_full_images"] = sum(r["kind"] == "full" for r in manifest["splits"]["test"])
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
    parser.add_argument("phase", choices=["train", "select", "test"])
    globals()[parser.parse_args().phase]()
