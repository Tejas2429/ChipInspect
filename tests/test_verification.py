import hashlib
import json

import joblib
import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from core.verification import (
    SCHEMA,
    SCHEMA_V2,
    hog_features,
    load_verifier,
    patch_features,
    verify_predictions,
)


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


def test_core_features_distinguish_localization_hidden_by_minimum_context_window():
    from core.evaluation import iou

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[30:32, 32] = 255
    a, b = [30, 30, 32, 32], [30.7, 30, 32.7, 32]
    old_a, old_b = patch_features(image, a, 0), patch_features(image, b, 0)
    assert np.array_equal(old_a, old_b) and iou(a, b) < 0.5
    new_a, new_b = (
        patch_features(image, a, 0, schema=SCHEMA_V2),
        patch_features(image, b, 0, schema=SCHEMA_V2),
    )
    assert new_a.shape == (1180,) and np.isfinite(new_a).all()
    assert np.array_equal(new_a[:592], old_a)
    assert not np.array_equal(new_a, new_b)


def test_quality_v2_load_and_runtime_dispatch_preserve_v1_compatibility(tmp_path):
    model = ExtraTreesClassifier(n_estimators=2, random_state=42).fit(
        np.array([np.zeros(1180), np.ones(1180)]), [0, 1]
    )
    path = tmp_path / "verifier.joblib"
    joblib.dump(model, path)
    descriptor = {"schema": SCHEMA_V2, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "verifier.json").write_text(json.dumps(descriptor))
    loaded = load_verifier(tmp_path, descriptor)
    assert loaded._chipinspect_schema == SCHEMA_V2
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    predictions = verify_predictions(
        loaded, image, [{"class_id": 0, "confidence": 0.8, "box": [10, 10, 20, 20]}]
    )
    assert len(predictions) == 1 and 0 <= predictions[0]["confidence"] <= 1
    with pytest.raises(ValueError, match="schema"):
        load_verifier(tmp_path, {**descriptor, "schema": SCHEMA})
