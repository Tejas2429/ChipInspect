import pytest

from core.aoi_calibration import search
from core.calibration import filter_predictions
from core.clean_evaluation import clean_metrics
from scripts import repair_replay


def test_reserved_images_remain_blocked_without_qualifying_model(monkeypatch, tmp_path):
    monkeypatch.setattr(repair_replay, "COMPARISON", tmp_path / "absent.json")
    monkeypatch.setattr(repair_replay, "read", lambda path: {"validation_gain": False})
    monkeypatch.setattr(
        repair_replay, "predict_rows", lambda *a, **kw: pytest.fail("No final inference allowed")
    )
    with pytest.raises(ValueError, match="remain sealed"):
        repair_replay.test()


def test_localization_training_overlap_is_class_aware_and_clipping_is_bounded():
    truth = [{"class_id": 0, "box": [0, 0, 10, 10]}]
    assert repair_replay.overlap([0, 0, 10, 10], 0, truth) == 1
    assert repair_replay.overlap([0, 0, 10, 10], 1, truth) == 0
    near = repair_replay.clipped([-5, 0, 5, 10], 20, 20)
    assert near == [0, 0, 5, 10]
    assert repair_replay.overlap(near, 0, truth) == 0.5
    assert repair_replay.overlap([0, 0, 4, 10], 0, truth) < 0.5


def test_clean_box_budget_and_protected_clean_subset_are_separate_constraints():
    truth = [{"class_id": 0, "box": [0, 0, 5, 5]}, {"class_id": 0, "box": [8, 0, 13, 5]}]
    rows = [
        {
            "kind": "full",
            "truth": truth,
            "predictions": [{**truth[0], "confidence": 0.9}, {**truth[1], "confidence": 0.8}],
            "is_clean": False,
        }
    ]
    normal = {
        "kind": "verified_clean",
        "truth": [],
        "is_clean": True,
        "label_source": "synthetic unit fixture",
        "predictions": [
            {"class_id": 0, "box": [20, 0, 25, 5], "confidence": 0.81},
            {"class_id": 0, "box": [30, 0, 35, 5], "confidence": 0.82},
        ],
    }
    reference = {"fp": 0, "fp_flagged_full_images": 0}
    kwargs = {"factor": 1.0, "clean_rows": [normal], "clean_budget": 1, "grid": [0.8, 0.815, 0.825, 0.9, 1.0]}
    _, unbounded = search(rows, reference, **kwargs)
    thresholds, bounded = search(rows, reference, clean_box_budget=1, **kwargs)
    assert unbounded["tp"] == 2 and bounded["tp"] == 1
    assert (
        clean_metrics([{**normal, "predictions": filter_predictions(normal["predictions"], thresholds)}])[
            "false_boxes"
        ]
        <= 1
    )
    thresholds, _ = search(rows, reference, protected_clean_rows=[normal], **kwargs)
    assert not filter_predictions(normal["predictions"], thresholds)
