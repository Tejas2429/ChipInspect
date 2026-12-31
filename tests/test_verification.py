import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from core.verification import SCHEMA, hog_features, load_verifier, patch_features, verify_predictions


def test_patch_features_are_finite_at_image_boundary_and_orientation_sensitive():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[10:50, 28:36] = 255
    feature = patch_features(image, [0, 0, 40, 40], 2)
    assert feature.shape == (592,) and np.isfinite(feature).all()
    assert not np.allclose(hog_features(image[:32, :32, 0]), hog_features(image[:32, :32, 0].T))
    with pytest.raises(ValueError):
        patch_features(image, [100, 100, 110, 110], 0)


def test_verifier_preserves_detector_score_and_handles_no_proposals():
    clean = np.zeros((64, 64, 3), dtype=np.uint8)
    defect = clean.copy()
    defect[20:40, 20:40] = 255
    box = [10, 10, 50, 50]
    classifier = ExtraTreesClassifier(n_estimators=5, random_state=42).fit(
        np.stack([patch_features(clean, box, 0), patch_features(defect, box, 0)]), [0, 1]
    )
    result = verify_predictions(classifier, defect, [{"class_id": 0, "confidence": 0.4, "box": box}])[0]
    assert result["detector_confidence"] == 0.4
    assert 0 <= result["confidence"] <= 1 and result["verifier_score"] == 1
    adjusted = verify_predictions(
        classifier, defect, [{"class_id": 0, "confidence": 0.4, "box": box}], detector_weight=0.25
    )[0]
    assert adjusted["confidence"] == pytest.approx(0.4**0.25)
    boosted = verify_predictions(
        classifier,
        defect,
        [{"class_id": 0, "confidence": 0.4, "box": box}],
        high_verifier_boost={"class_ids": [0], "min_verifier_score": 0.95, "detector_weight": 0.25},
    )[0]
    assert boosted["confidence"] == pytest.approx(0.4**0.25)
    assert boosted["confidence"] >= result["confidence"]
    unchanged = verify_predictions(
        classifier,
        defect,
        [{"class_id": 0, "confidence": 0.4, "box": box}],
        high_verifier_boost={"class_ids": [2], "min_verifier_score": 0.95, "detector_weight": 0.25},
    )[0]
    assert unchanged["confidence"] == result["confidence"]
    for weight in [-0.1, 1.1, float("nan")]:
        with pytest.raises(ValueError, match="weight"):
            verify_predictions(classifier, defect, [], detector_weight=weight)
    assert verify_predictions(classifier, clean, []) == []


def test_verifier_artifact_integrity_and_feature_schema(tmp_path):
    classifier = ExtraTreesClassifier(n_estimators=2, random_state=1).fit(
        np.array([np.zeros(592), np.ones(592)]), [0, 1]
    )
    path = tmp_path / "verifier.joblib"
    joblib.dump(classifier, path)
    metadata = {"schema": SCHEMA, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "verifier.json").write_text(json.dumps(metadata))
    assert load_verifier(tmp_path, metadata).n_jobs == 1
    with pytest.raises(ValueError, match="schema"):
        load_verifier(tmp_path, {**metadata, "schema": "unknown"})
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_verifier(tmp_path, metadata)
