import pytest

from core.average_precision import average_precision


def box(label=0, score=1):
    return {"class_id": label, "confidence": score, "box": [0, 0, 10, 10]}


def test_perfect_detector_and_missing_defect():
    perfect = [{"truth": [box()], "predictions": [box()]}]
    assert average_precision(perfect)["map50_95"] == pytest.approx(1)
    partial = perfect + [{"truth": [box()], "predictions": []}]
    assert average_precision(partial)["map50"] == pytest.approx(51 / 101)


def test_false_detection_on_normal_frame_counts_and_wrong_class_does_not_match():
    rows = [
        {"truth": [], "predictions": [box(score=0.9)]},
        {"truth": [box()], "predictions": [box(score=0.8)]},
    ]
    assert average_precision(rows)["map50"] == pytest.approx(0.5)
    assert average_precision([{"truth": [box()], "predictions": [box(label=1)]}])["map50"] == 0
