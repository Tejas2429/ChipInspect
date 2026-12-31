import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from core.images import decode_image
from core.verification import SCHEMA, patch_features


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cache", type=Path, required=True, help="Training prediction cache used only for hard negatives"
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/models/pcb_verifier"))
    a = p.parse_args()
    cache_meta = json.loads(a.cache.with_suffix(".meta.json").read_text())
    if cache_meta["split"] != "train":
        raise ValueError("Verifier fitting is restricted to training data")
    data = Path(cache_meta["data"])
    manifest = json.loads((data / "manifest.json").read_text())
    rng = np.random.default_rng(42)
    features, labels = [], []
    from core.evaluation import labels_to_boxes

    for entry in manifest["splits"]["train"]:
        image = decode_image(Path(entry["image"]).read_bytes())
        normal = decode_image(Path(entry["template"]).read_bytes())
        truth = labels_to_boxes(
            data / "labels/train" / (entry["id"] + ".txt"), image.shape[1], image.shape[0]
        )
        for gt in truth:
            for repeat in range(2):
                box = np.array(gt["box"], dtype=float)
                if repeat:
                    dx = rng.uniform(-0.1, 0.1) * (box[2] - box[0])
                    dy = rng.uniform(-0.1, 0.1) * (box[3] - box[1])
                    box += [dx, dy, dx, dy]
                for candidate, target in [(image, 1), (normal, 0)]:
                    features.append(patch_features(candidate, box, gt["class_id"]))
                    labels.append(target)
    paired = len(labels)
    for line in a.cache.read_text().splitlines():
        row = json.loads(line)
        if row["truth"]:
            continue
        image = decode_image((data / "images/train" / (row["id"] + ".jpg")).read_bytes())
        hard = sorted(
            [p for p in row["predictions"] if p["confidence"] >= 0.15],
            key=lambda p: p["confidence"],
            reverse=True,
        )[:6]
        for prediction in hard:
            features.append(patch_features(image, prediction["box"], prediction["class_id"]))
            labels.append(0)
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
    a.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, a.output / "verifier.joblib", compress=3)
    metadata = {
        "schema": SCHEMA,
        "sha256": hashlib.sha256((a.output / "verifier.joblib").read_bytes()).hexdigest(),
        "paired_crops": paired,
        "hard_negatives": len(labels) - paired,
        "positive_crops": sum(labels),
        "training_samples": len(labels),
        "training_images": len(manifest["splits"]["train"]),
        "dataset_manifest_sha256": cache_meta["dataset_manifest_sha256"],
        "fit_split": "train",
        "no_reference_at_inference": True,
        "proposal_confidence": 0.05,
        "score_rule": "sqrt(detector_confidence * verifier_probability); uncalibrated ranking score",
    }
    (a.output / "verifier.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
