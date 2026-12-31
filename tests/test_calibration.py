import pytest

from core.calibration import calibrate_classes, filter_predictions, operating_metrics


def detection(label, confidence):
    return {"class_id": label, "confidence": confidence, "box": [0, 0, 10, 10]}


def test_class_thresholds_recover_low_confidence_class_without_clean_false_alarms():
    rows = [
        {"truth": [detection(0, 1)], "predictions": [detection(0, 0.6)]},
        {"truth": [detection(1, 1)], "predictions": [detection(1, 0.9)]},
        {"truth": [], "predictions": [detection(0, 0.4)]},
        {"truth": [], "predictions": [detection(1, 0.6)]},
    ]
    thresholds, metrics = calibrate_classes(rows, max_normal_fpr=0, classes=2, min_precision=0.99)
    assert metrics["recall"] == 1 and metrics["normal_false_reject_rate"] == 0
    assert 0.4 < thresholds[0] <= 0.6 and 0.6 < thresholds[1] <= 0.9


def test_false_alarm_budget_counts_images_once_not_detection_boxes():
    rows = [
        {"truth": [], "predictions": [detection(0, 0.5), detection(1, 0.5)]},
        {"truth": [], "predictions": []},
    ]
    assert operating_metrics(rows, [0.1, 0.1])["normal_false_reject_rate"] == 0.5
    assert len(filter_predictions(rows[0]["predictions"], [0.4, 0.6])) == 1


def test_calibration_requires_normal_validation_data():
    with pytest.raises(ValueError, match="Normal validation"):
        calibrate_classes([{"truth": [detection(0, 1)], "predictions": []}], classes=1)
