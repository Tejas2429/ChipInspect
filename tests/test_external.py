import json
from pathlib import Path

import numpy as np
import pytest

from core.external_data import COMMON_CLASSES, external_metrics, read_coco
from core.images import detector_domain_warnings, png_bytes
from scripts.evaluate_external import prepare


def test_external_taxonomy_preserves_unsupported_defects(tmp_path):
    (tmp_path / "annotations").mkdir()
    categories = [
        {"id": i + 1, "name": name}
        for i, name in enumerate(["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"])
    ]
    for split in ["train", "val"]:
        source = {
            "categories": categories,
            "images": [{"id": 1, "file_name": "a.jpg", "width": 226, "height": 226}],
            "annotations": [{"image_id": 1, "category_id": 6, "bbox": [1, 2, 10, 20]}],
        }
        (tmp_path / f"annotations/instances_{split}2017.json").write_text(json.dumps(source))
    row = read_coco(tmp_path)[0]
    assert COMMON_CLASSES == {"SH": 1, "SP": 3, "SC": 4, "OP": 0, "MB": 2}
    assert row["truth"] == []
    assert row["is_clean"] is False
    assert row["all_truth"][0]["native_class"] == "HB"
    metrics = external_metrics(
        [{**row, "predictions": [{"class_id": 0, "box": [1, 2, 11, 22], "confidence": 0.9}]}]
    )
    assert metrics["fp"] == 1
    assert metrics["clean_false_alarm_rate"] is None
    assert metrics["verified_clean_images"] == 0


def test_external_metric_counts_only_explicit_normals_and_supported_classes():
    row = {
        "truth": [],
        "is_clean": True,
        "predictions": [{"class_id": 5, "box": [0, 0, 5, 5], "confidence": 0.9}],
    }
    result = external_metrics([row])
    assert result["unscored_model_class_predictions"] == 1
    assert result["clean_false_alarm_rate"] == 0
    assert result["fp"] == 0


def test_preprocessing_polarity_and_scaling():
    image = np.zeros((226, 226, 3), dtype=np.uint8)
    image[50:100, 50:100] = [220, 130, 100]
    transformed = prepare(image, "binary640")
    assert transformed.shape == (640, 640, 3)
    assert transformed[0, 0, 0] == 255
    assert transformed[200, 200, 0] == 0
    assert prepare(image, "raw") is image


def test_domain_checks_cover_grayscale_photos_and_small_binary_crops():
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    image[100:300] = 255
    assert detector_domain_warnings(image) == []
    assert any("dimensions" in warning for warning in detector_domain_warnings(image[:226, :226]))
    image[:] = 120
    assert any("tones" in warning for warning in detector_domain_warnings(image))


def test_api_no_detection_on_small_grayscale_photo_requires_review(client):
    from types import SimpleNamespace

    client.app.state.service.yolo = SimpleNamespace(
        predict=lambda image: [], version="test-detector", threshold=0.7, metadata={}, verifier=None
    )
    image = np.tile(np.arange(226, dtype=np.uint8)[None, :, None], (226, 1, 3))
    response = client.post(
        "/inspect", data={"mode": "yolo"}, files={"file": ("aoi.png", png_bytes(image), "image/png")}
    )
    assert response.status_code == 201
    result = response.json()
    assert result["outcome"] == "review_required"
    assert not result["detections"]
    assert any("dimensions" in message for message in result["warnings"])
    assert client.get("/inspections/" + result["id"]).json()["outcome"] == "review_required"


def test_actual_external_protocol_disjoint_and_five_classes_present():
    path = Path("data/external/dspcbsd/manifest.json")
    if not path.exists():
        pytest.skip("External dataset not installed")
    manifest = json.loads(path.read_text())
    diagnostic, test = (manifest["selected"][key] for key in ["diagnostic", "sealed_test"])
    assert len(diagnostic) == 256 and len(test) == 512
    assert not ({r["group"] for r in diagnostic} & {r["group"] for r in test})
    assert not ({r["pixel_sha256"] for r in diagnostic} & {r["pixel_sha256"] for r in test})
    assert {g["class_id"] for r in test for g in r["truth"]} == set(range(5))
    assert not manifest["prior_exact_overlap"]
