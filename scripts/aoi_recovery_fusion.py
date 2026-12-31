"""Bounded validation-only score-fusion and train-only forest ensemble ablations."""

import copy
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

from core.images import decode_image
from core.verification import load_verifier, patch_features
from scripts.recover_aoi import BASE, CACHE, digest, read, write_new


def main():
    root = Path("artifacts/models")
    current = read(BASE / "metadata.json")
    fresh = root / "aoi_recovery_refreshed_verifier"
    fresh_meta = read(fresh / "metadata.json")
    amendment = {
        "reason": "A refreshed verifier improves validation TP by only one at the full false-alarm budget. Before any final inference, test equal forest pooling and a fixed global detector/verifier score-weight grid .25/.5/.75 to improve constrained ranking. No fitting on validation labels beyond threshold/fusion selection; all final gates unchanged.",
        "sources": {
            "accepted": digest(BASE / "metadata.json"),
            "refreshed": digest(fresh / "metadata.json"),
        },
        "candidates": "Accepted/refreshed/pooled forests with detector_weight .25,.5,.75; original accepted .5 is control, refreshed .5 already in prior trials.",
    }
    amendment_path = Path("docs/aoi-recovery-fusion-amendment.json")
    if amendment_path.exists():
        assert read(amendment_path) == amendment
    else:
        write_new(amendment_path, amendment)
    old_classifier = load_verifier(BASE, current["verifier"])
    new_classifier = load_verifier(fresh, fresh_meta["verifier"])
    pooled = copy.deepcopy(new_classifier)
    pooled.estimators_ = old_classifier.estimators_ + new_classifier.estimators_
    pooled.n_estimators = len(pooled.estimators_)
    pooled.n_jobs = 1
    # Verify actual fitted-tree pooling before creating any deployable artifact.
    example = next(r for r in read(current["validation_predictions_path"]) if r["predictions"])
    image = decode_image(Path(example["path"]).read_bytes())
    features = np.stack([patch_features(image, p["box"], p["class_id"]) for p in example["predictions"]])
    np.testing.assert_allclose(
        pooled.predict_proba(features),
        0.5 * (old_classifier.predict_proba(features) + new_classifier.predict_proba(features)),
        atol=1e-12,
    )
    pooled_dir = root / "aoi_recovery_pooled_verifier"
    shutil.copytree(fresh, pooled_dir)
    joblib.dump(pooled, pooled_dir / "verifier.joblib", compress=3)
    verifier = {
        **fresh_meta["verifier"],
        "sha256": digest(pooled_dir / "verifier.joblib"),
        "ensemble_components": [current["verifier"], fresh_meta["verifier"]],
        "ensemble_rule": "Equal mean of two separately trained 160-tree forests; overlapping training examples are not independent samples.",
    }
    (pooled_dir / "verifier.json").write_text(json.dumps(verifier, indent=2))
    pooled_meta = {**fresh_meta, "verifier": verifier, "recovery_operation": "pooled_verifier"}
    (pooled_dir / "metadata.json").write_text(json.dumps(pooled_meta, indent=2))
    names = []
    for source, directory, weights in [
        ("accepted", BASE, [0.25, 0.75]),
        ("refreshed", fresh, [0.25, 0.75]),
        ("pooled", pooled_dir, [0.25, 0.5, 0.75]),
    ]:
        for weight in weights:
            name = f"{source}_fusion_{int(weight * 100)}"
            names.append(name)
            target = root / ("aoi_recovery_" + name)
            shutil.copytree(directory, target)
            meta = read(target / "metadata.json")
            meta["verifier"] = {
                **meta["verifier"],
                "detector_weight": weight,
                "score_rule": f"detector_confidence**{weight} * verifier_probability**{1 - weight}; uncalibrated ranking score",
            }
            meta["recovery_operation"] = name
            (target / "verifier.json").write_text(json.dumps(meta["verifier"], indent=2))
            (target / "metadata.json").write_text(json.dumps(meta, indent=2))
            for split, old_path in [
                ("val", current["validation_predictions_path"]),
                ("clean", "artifacts/next_batch/baseline-clean-val.json"),
            ]:
                old_rows = read(old_path)
                new_rows = read(CACHE / f"refreshed_verifier-{split}.json")
                result = []
                for old, new in zip(old_rows, new_rows, strict=True):
                    assert old["id"] == new["id"] and old["sha256"] == new["sha256"]
                    predictions = []
                    for a, b in zip(old["predictions"], new["predictions"], strict=True):
                        assert (
                            a["class_id"] == b["class_id"]
                            and a["box"] == b["box"]
                            and a["detector_confidence"] == b["detector_confidence"]
                        )
                        score = (
                            a["verifier_score"]
                            if source == "accepted"
                            else b["verifier_score"]
                            if source == "refreshed"
                            else 0.5 * (a["verifier_score"] + b["verifier_score"])
                        )
                        confidence = (
                            float(np.sqrt(a["detector_confidence"] * score))
                            if weight == 0.5
                            else float(a["detector_confidence"] ** weight * score ** (1 - weight))
                        )
                        predictions.append({**a, "verifier_score": score, "confidence": confidence})
                    result.append({**old, "predictions": predictions})
                write_new(CACHE / f"{name}-{split}.json", result)
    write_new(CACHE / "fusion-candidates.json", names)
    print({"fusion_variants": names}, flush=True)


if __name__ == "__main__":
    main()
