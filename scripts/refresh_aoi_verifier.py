"""Refresh crop verification with full training replay and additional real AOI images."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from core.batched_prediction import bounded_predictions
from core.evaluation import iou
from core.images import decode_image
from core.inference import YoloDetector
from core.verification import SCHEMA, patch_features, verify_predictions
from scripts.recover_aoi import BASE, CACHE, ROOT, digest, read, write_new


def main():
    target = Path("artifacts/models/aoi_recovery_refreshed_verifier")
    if target.exists():
        raise RuntimeError("Refreshed verifier already exists")
    original = read("data/aoi/manifest.json")["splits"]["train"]
    extension = read("data/aoi_next_batch/manifest.json")["splits"]["train"]
    rows = list({r["sha256"]: r for r in original + extension}.values())
    excluded = {r["group"] for rs in read(ROOT / "manifest.json")["splits"].values() for r in rs}
    assert not excluded & {r["group"] for r in rows}
    write_new(
        "docs/aoi-recovery-verifier-amendment.json",
        {
            "candidate": "refreshed_verifier",
            "reason": "Test training-distribution coverage while retaining full original replay, accepted YOLO weights and unchanged verifier hyperparameters. Add only next-batch training images; never validation or final data. No YOLO change in this candidate.",
            "training_images": len(rows),
            "source_manifests": {
                p: digest(p) for p in ["data/aoi/manifest.json", "data/aoi_next_batch/manifest.json"]
            },
            "prior_protocol_sha256": digest("docs/aoi-recovery-protocol.json"),
            "selection": "Add this fifth candidate to the same frozen validation-only threshold search and fresh gates before final inference.",
        },
    )
    write_new(ROOT / "verifier-training-manifest.json", {"train": rows})
    model = YoloDetector(BASE)
    generator = bounded_predictions(
        model.model,
        [r["path"] for r in rows],
        batch=4,
        imgsz=416,
        conf=0.05,
        rect=False,
        device="cpu",
        verbose=False,
        max_det=300,
    )
    features, labels = [], []
    rng = np.random.default_rng(42)
    by_path = {str(Path(r["path"]).resolve()): r for r in rows}
    seen = set()
    for index, result in enumerate(generator):
        path = str(Path(result.path).resolve())
        assert path not in seen
        seen.add(path)
        row = by_path[path]
        assert digest(path) == row["sha256"]
        image = decode_image(Path(path).read_bytes())
        for gt in row["truth"]:
            for repeat in range(3):
                box = np.asarray(gt["box"], dtype=float).copy()
                if repeat:
                    dx, dy = rng.uniform(-0.08, 0.08, size=2) * [box[2] - box[0], box[3] - box[1]]
                    box += [dx, dy, dx, dy]
                features.append(patch_features(image, box, gt["class_id"]))
                labels.append(1)
        if row["kind"] == "roi_proxy":
            for label in range(5):
                features.append(patch_features(image, [24, 24, 72, 72], label))
                labels.append(0)
        negatives = 0
        for proposal in result.boxes:
            label = int(proposal.cls.item())
            if label >= 5:
                continue
            box = [round(float(v), 2) for v in proposal.xyxy[0].tolist()]
            overlap = max((iou(box, gt["box"]) for gt in row["truth"] if gt["class_id"] == label), default=0)
            if 0.25 <= overlap < 0.5:
                continue
            if overlap < 0.25:
                if negatives >= 8:
                    continue
                negatives += 1
            features.append(patch_features(image, box, label))
            labels.append(int(overlap >= 0.5))
        if index % 1024 == 0:
            print(f"Training crops: {index}/{len(rows)}", flush=True)
    assert len(seen) == len(rows)
    classifier = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=20,
        min_samples_leaf=2,
        max_features=0.65,
        class_weight="balanced",
        n_jobs=4,
        random_state=42,
    )
    classifier.fit(np.stack(features), labels)
    shutil.copytree(BASE, target)
    joblib.dump(classifier, target / "verifier.joblib", compress=3)
    verifier = {
        "schema": SCHEMA,
        "sha256": digest(target / "verifier.joblib"),
        "fit_split": "train",
        "training_samples": len(labels),
        "positive_crops": sum(labels),
        "negative_crops": len(labels) - sum(labels),
        "training_images": len(rows),
        "proposal_confidence": 0.05,
        "score_rule": "sqrt(detector_confidence * verifier_probability); uncalibrated ranking score",
        "dataset_manifest_sha256": digest(ROOT / "verifier-training-manifest.json"),
        "proposal_checkpoint_sha256": model.metadata["sha256"],
        "no_reference_at_inference": True,
    }
    (target / "verifier.json").write_text(json.dumps(verifier, indent=2))
    metadata = read(target / "metadata.json")
    metadata.update(
        verifier=verifier,
        recovery_operation="refreshed_verifier",
        recovery_manifest_sha256=digest(ROOT / "manifest.json"),
    )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
    classifier.n_jobs = 1
    for label, path in [
        ("val", model.metadata["validation_predictions_path"]),
        ("clean", "artifacts/next_batch/baseline-clean-val.json"),
    ]:
        verified = []
        for row in read(path):
            proposals = [{**p, "confidence": p["detector_confidence"]} for p in row["predictions"]]
            verified.append(
                {
                    **row,
                    "predictions": verify_predictions(
                        classifier, decode_image(Path(row["path"]).read_bytes()), proposals
                    ),
                }
            )
        write_new(CACHE / f"refreshed_verifier-{label}.json", verified)
    print({"trained": True, "images": len(rows), "samples": len(labels)}, flush=True)


if __name__ == "__main__":
    main()
