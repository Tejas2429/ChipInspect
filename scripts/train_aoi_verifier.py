"""Fit a real-AOI crop verifier using training data only; reserve last fresh groups."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from core.batched_prediction import bounded_predictions
from core.dataset import CLASSES
from core.evaluation import iou
from core.images import decode_image, png_bytes
from core.inference import YoloDetector
from core.verification import SCHEMA, patch_features
from scripts.prepare_aoi import normal_crop


def main():
    target = Path("artifacts/models/aoi_verifier_v3")
    if target.exists():
        raise RuntimeError("Do not overwrite trained verifier")
    old = json.loads(Path("data/aoi/manifest.json").read_text())
    v2 = json.loads(Path("data/aoi_recall_v2/manifest.json").read_text())
    source = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    used = set(v2["excluded_previous_test_groups"]) | {r["group"] for r in v2["splits"]["test"]}
    fresh = [r for r in source["partitions"]["sealed_test"] if r["group"] not in used]
    root = Path("data/aoi_verifier_v3")
    root.mkdir(parents=True, exist_ok=True)
    (root / "proxies").mkdir(exist_ok=True)
    test = []
    for index, row in enumerate(fresh):
        content = Path(row["path"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
        test.append({**row, "kind": "full"})
        crop = normal_crop(decode_image(content), row["all_truth"], row["sha256"])
        if crop is not None:
            data = png_bytes(crop)
            path = root / "proxies" / f"{index:04d}.png"
            path.write_bytes(data)
            test.append(
                {
                    "id": row["id"] + "-roi",
                    "path": str(path.resolve()),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "truth": [],
                    "all_truth": [],
                    "kind": "roi_proxy",
                    "is_clean": False,
                    "group": row["group"],
                }
            )
    assert not {r["group"] for r in test} & (
        {r["group"] for r in old["splits"]["train"]} | {r["group"] for r in v2["splits"]["val"]} | used
    )
    manifest = {
        "splits": {"val": v2["splits"]["val"], "test": test},
        "previous_test_groups_excluded": sorted(used),
        "protocol": "After rejected resolution-only v2, fit one 160-tree ExtraTrees verifier on original AOI train-only GT/jitter, proposals and ROI negatives. Select 320 or 416 input with class thresholds on the same extended validation set; require greater TP at <=50% baseline FP boxes and FP-image counts, zero proxy flags; if no gain, try <=65%, then <=80%. No weight training or use of any previous test for fitting/calibration. Open remaining untouched groups once; require greater fresh TP and no increase in FP boxes, FP images or ROI flags. Reject if any fresh gate fails.",
        "limits": v2["limits"],
        "baseline_metadata_sha256": v2["baseline_metadata_sha256"],
        "test_full_images": len(fresh),
    }
    if (root / "manifest.json").exists():
        assert json.loads((root / "manifest.json").read_text()) == manifest
    else:
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    Path("docs/aoi-verifier-v3-protocol.json").write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "splits"}, indent=2)
    )
    model = YoloDetector(Path("artifacts/models/aoi_before_recall_v2"))
    train = old["splits"]["train"]
    features, labels = [], []
    rng = np.random.default_rng(42)
    paths = [r["path"] for r in train]
    results = bounded_predictions(
        model.model,
        paths,
        imgsz=416,
        conf=0.05,
        batch=4,
        rect=False,
        device="cpu",
        verbose=False,
        max_det=300,
    )
    by_path = {str(Path(r["path"]).resolve()): r for r in train}
    seen = set()
    for index, result in enumerate(results):
        resolved = str(Path(result.path).resolve())
        assert resolved not in seen
        seen.add(resolved)
        record = by_path[resolved]
        image = decode_image(Path(record["path"]).read_bytes())
        assert hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() == record["sha256"]
        for gt in record["truth"]:
            for repeat in range(3):
                box = np.array(gt["box"], dtype=float)
                if repeat:
                    dx = rng.uniform(-0.08, 0.08) * (box[2] - box[0])
                    dy = rng.uniform(-0.08, 0.08) * (box[3] - box[1])
                    box += [dx, dy, dx, dy]
                features.append(patch_features(image, box, gt["class_id"]))
                labels.append(1)
        if record["kind"] == "roi_proxy":
            for label in range(5):
                features.append(patch_features(image, [24, 24, 72, 72], label))
                labels.append(0)
        hard = 0
        for box in result.boxes:
            label = int(box.cls.item())
            if label >= len(CLASSES) - 1:
                continue
            coordinates = [round(float(x), 2) for x in box.xyxy[0].tolist()]
            overlap = max(
                [iou(coordinates, g["box"]) for g in record["truth"] if g["class_id"] == label], default=0
            )
            if 0.25 <= overlap < 0.5:
                continue
            if overlap < 0.25:
                if hard >= 8:
                    continue
                hard += 1
            features.append(patch_features(image, coordinates, label))
            labels.append(int(overlap >= 0.5))
        if index % 512 == 0:
            print(f"Train-only crops {index}/{len(train)}; samples {len(labels)}", flush=True)
    assert len(seen) == len(train)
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
    target.mkdir(parents=True)
    joblib.dump(classifier, target / "verifier.joblib", compress=3)
    metadata = {
        "schema": SCHEMA,
        "sha256": hashlib.sha256((target / "verifier.joblib").read_bytes()).hexdigest(),
        "fit_split": "train",
        "training_samples": len(labels),
        "positive_crops": sum(labels),
        "negative_crops": len(labels) - sum(labels),
        "training_images": len(train),
        "proposal_confidence": 0.05,
        "score_rule": "sqrt(detector_confidence * verifier_probability); uncalibrated ranking score",
        "dataset_manifest_sha256": hashlib.sha256(Path("data/aoi/manifest.json").read_bytes()).hexdigest(),
        "no_reference_at_inference": True,
    }
    (target / "verifier.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
