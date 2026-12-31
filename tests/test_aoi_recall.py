import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.aoi_calibration import measured, search
from core.batched_prediction import bounded_predictions
from core.dataset import CLASSES
from core.images import png_bytes
from scripts.compare_aoi_recall import acceptable


def prediction(label, confidence, box):
    return {"class_id": label, "confidence": confidence, "box": box}


def test_large_image_lists_are_bounded_before_predictor_loading():
    class Predictor:
        def predict(self, paths, **kwargs):
            assert len(paths) <= 4
            assert kwargs["stream"] is False
            return list(paths)

    inputs = list(range(1003))
    assert list(bounded_predictions(Predictor(), inputs)) == inputs


def test_aoi_verifier_score_rule_is_saved_with_inspection(client):
    rule = "sqrt(detector_confidence * verifier_probability); uncalibrated ranking score"
    client.app.state.service.aoi = SimpleNamespace(
        predict=lambda image: [],
        version="verified-aoi",
        verifier=object(),
        metadata={"classes": CLASSES, "verifier": {"score_rule": rule}},
        class_thresholds=[0.5] * 5 + [1.0],
    )
    response = client.post(
        "/inspect",
        data={"mode": "aoi"},
        files={"file": ("aoi.png", png_bytes(np.zeros((226, 226, 3), dtype=np.uint8)), "image/png")},
    )
    assert response.status_code == 201
    item = response.json()
    assert item["thresholds"]["score_rule"] == rule
    assert client.get("/inspections/" + item["id"]).json()["thresholds"]["score_rule"] == rule


def test_recall_search_trades_class_thresholds_without_false_alarm_increase():
    good = [0, 0, 10, 10]
    bad = [20, 20, 30, 30]
    rows = [
        {
            "kind": "full",
            "is_clean": False,
            "truth": [{"class_id": 0, "box": good}],
            "predictions": [prediction(0, 0.3, good)],
        },
        {
            "kind": "full",
            "is_clean": False,
            "truth": [{"class_id": 1, "box": good}],
            "predictions": [prediction(1, 0.8, good), prediction(1, 0.45, bad)],
        },
        {"kind": "roi_proxy", "is_clean": False, "truth": [], "predictions": [prediction(0, 0.15, bad)]},
    ]
    baseline = measured(rows, [0.4] * 5 + [1.0])
    thresholds, result = search(rows, baseline, buffered=True)
    assert (
        result["tp"] == 2
        and result["fp"] == result["fp_flagged_full_images"] == result["roi_proxy_flags"] == 0
    )
    assert thresholds[0] <= 0.3 and thresholds[1] > 0.45
    assert acceptable(baseline, result)
    assert result["verified_clean_images"] == 0 and result["clean_false_alarm_rate"] is None


def test_no_increase_gate_checks_boxes_images_and_proxy_flags_individually():
    baseline = {"tp": 10, "fp": 3, "fp_flagged_full_images": 2, "roi_proxy_flags": 0}
    improved = {**baseline, "tp": 11}
    assert acceptable(baseline, improved)
    for key in ["fp", "fp_flagged_full_images", "roi_proxy_flags"]:
        assert not acceptable(baseline, {**improved, key: baseline[key] + 1})
    assert not acceptable(baseline, baseline)


def test_actual_recall_holdout_is_unseen_and_group_disjoint():
    path = Path("data/aoi_recall_v2/manifest.json")
    if not path.exists():
        pytest.skip("Recall data not installed")
    manifest = json.loads(path.read_text())
    original = json.loads(Path("data/aoi/manifest.json").read_text())
    full = [r for r in manifest["splits"]["test"] if r["kind"] == "full"]
    assert len(full) == 512
    assert {g["class_id"] for r in full for g in r["truth"]} == set(range(5))
    groups = {r["group"] for r in full}
    disallowed = (
        set(manifest["excluded_previous_test_groups"])
        | {r["group"] for r in manifest["splits"]["val"]}
        | {r["group"] for r in original["splits"]["train"]}
    )
    assert not groups & disallowed
    assert not {r["sha256"] for r in manifest["splits"]["test"]} & {
        r["sha256"] for r in manifest["splits"]["val"]
    }
    fresh_hashes = {r["sha256"] for r in manifest["splits"]["test"]}
    assert not fresh_hashes & {r["sha256"] for r in original["splits"]["train"] + original["splits"]["test"]}


def test_verifier_final_holdout_excludes_all_previous_test_rounds():
    path = Path("data/aoi_verifier_v3/manifest.json")
    if not path.exists():
        pytest.skip("Verifier experiment data not installed")
    manifest = json.loads(path.read_text())
    original = json.loads(Path("data/aoi/manifest.json").read_text())
    full = [r for r in manifest["splits"]["test"] if r["kind"] == "full"]
    assert len(full) == manifest["test_full_images"]
    groups = {r["group"] for r in full}
    excluded = (
        set(manifest["previous_test_groups_excluded"])
        | {r["group"] for r in manifest["splits"]["val"]}
        | {r["group"] for r in original["splits"]["train"]}
    )
    assert not groups & excluded
    assert not any(r["is_clean"] for r in manifest["splits"]["test"])
    assert not {r["sha256"] for r in manifest["splits"]["test"]} & {
        r["sha256"] for r in manifest["splits"]["val"] + original["splits"]["train"]
    }
