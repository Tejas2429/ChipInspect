import json

import numpy as np
import pytest

from core.dataset import CLASSES, convert_box
from core.evaluation import iou, match, select_operating_threshold
from core.images import ImageError, decode_image, png_bytes
from core.inference import ModelUnavailable, YoloDetector


def test_deeppcb_class_ids_and_coordinates():
    result = convert_box("10 20 30 60 6", 100, 100).split()
    assert result[0] == "5"
    assert list(map(float, result[1:])) == [0.2, 0.4, 0.2, 0.4]
    assert CLASSES[5] == "pin_hole"


@pytest.mark.parametrize("line", ["10 10 9 20 1", "0 0 101 20 1", "0 0 10 20 7"])
def test_invalid_annotation_rejected(line):
    with pytest.raises(ValueError):
        convert_box(line, 100, 100)


def test_image_dimensions_and_pixel_limit():
    with pytest.raises(ImageError):
        decode_image(png_bytes(np.zeros((16, 16, 3), dtype=np.uint8)))
    with pytest.raises(ImageError):
        decode_image(png_bytes(np.zeros((100, 100, 3), dtype=np.uint8)), max_pixels=100)


def test_matching_does_not_double_count_or_ignore_class():
    truth = [{"class_id": 0, "box": [0, 0, 10, 10]}]
    predictions = [
        {"class_id": 0, "box": [0, 0, 10, 10], "confidence": 0.9},
        {"class_id": 0, "box": [0, 0, 10, 10], "confidence": 0.8},
    ]
    assert match(predictions, truth) == {"tp": 1, "fp": 1, "fn": 0}
    predictions[0]["class_id"] = 1
    assert match(predictions[:1], truth) == {"tp": 0, "fp": 1, "fn": 1}
    assert match(predictions[:1], truth, class_aware=False)["tp"] == 1
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0


def test_operating_point_uses_normal_validation_constraint():
    sweep = {
        "0.2": {"f2": 0.9, "precision": 0.7, "normal_false_reject_rate": 0.6},
        "0.5": {"f2": 0.8, "precision": 0.8, "normal_false_reject_rate": 0.08},
        "0.9": {"f2": 0.5, "precision": 0.95, "normal_false_reject_rate": 0.02},
    }
    assert select_operating_threshold(sweep, 100, 0.1) == (0.5, True)
    assert select_operating_threshold(sweep, 0, 0.1) == (0.2, True)
    assert select_operating_threshold(sweep, 100, 0.01) == (0.9, False)
    with pytest.raises(ValueError):
        select_operating_threshold(sweep, 100, -1)


def test_wrong_model_class_mapping_and_checksum(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"not a model")
    (tmp_path / "metadata.json").write_text(json.dumps({"trained_for_pcb": True, "classes": ["person"]}))
    with pytest.raises(ModelUnavailable, match="six PCB"):
        YoloDetector(tmp_path)
    (tmp_path / "metadata.json").write_text(
        json.dumps({"trained_for_pcb": True, "classes": CLASSES, "sha256": "wrong"})
    )
    with pytest.raises(ModelUnavailable, match="checksum"):
        YoloDetector(tmp_path)


def test_manifest_test_membership_and_group_split():
    from pathlib import Path

    manifest_path = Path("data/pcb/manifest.json")
    if not manifest_path.exists():
        pytest.skip("Run prepare_data to exercise actual dataset audit")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["counts"]["test"] == 500
    assert sum(manifest["counts"].values()) == 1500
    assert not (
        {x["source_group"] for x in manifest["splits"]["train"]}
        & {x["source_group"] for x in manifest["splits"]["val"]}
    )
    hashes = [x["sha256"] for entries in manifest["splits"].values() for x in entries]
    assert len(set(hashes)) == 1500
