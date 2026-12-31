import csv
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from core.images import png_bytes
from tests.conftest import inspect_pair


def test_readiness_is_mode_specific(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").status_code == 503
    assert client.get("/ready", params={"mode": "reference"}).status_code == 200
    assert client.get("/models").json()["models"]["yolo"]["ready"] is False


def test_inspect_boxes_history_images_and_metrics(client, pair):
    result = inspect_pair(client, pair)
    assert result["outcome"] == "defect_detected"
    assert len(result["detections"]) == 1
    assert result["detections"][0]["box"] == [18, 48, 42, 67]
    assert result["detections"][0]["confidence"] is None
    assert result["sha256"] and result["processing_ms"] > 0
    record = client.get("/inspections/" + result["id"]).json()
    assert record == result
    assert client.get(result["annotated_url"]).headers["content-type"] == "image/png"
    assert client.get(result["original_url"]).content != client.get(result["annotated_url"]).content
    assert client.get("/inspections", params={"class_name": "difference"}).json()["total"] == 1
    assert client.get("/inspections", params={"class_name": "open"}).json()["total"] == 0
    assert client.get("/inspections", params={"outcome": "no_defect_detected"}).json()["total"] == 0
    metrics = client.get("/metrics").text
    assert 'chipinspect_inspections_total{mode="reference",outcome="defect_detected"} 1.0' in metrics
    assert result["id"] not in metrics


def test_clean_reference_has_no_detections(client, pair):
    normal = pair[1]
    result = inspect_pair(client, (normal, normal))
    assert result["outcome"] == "no_defect_detected"
    assert not result["detections"]


def test_blank_requires_review(client):
    blank = png_bytes(np.zeros((64, 64, 3), dtype=np.uint8))
    result = inspect_pair(client, (blank, blank))
    assert result["outcome"] == "review_required"
    assert result["warnings"]


def test_noisy_reference_rejected_without_false_pass(client):
    normal = np.zeros((256, 256, 3), dtype=np.uint8)
    image = normal.copy()
    for y in range(20):
        for x in range(20):
            image[2 + y * 10 : 5 + y * 10, 2 + x * 10 : 5 + x * 10] = 255
    response = client.post(
        "/inspect",
        data={"mode": "reference"},
        files={"file": ("noisy.png", png_bytes(image)), "reference": ("normal.png", png_bytes(normal))},
    )
    assert response.status_code == 422
    assert "Too many differences" in response.json()["detail"]
    assert client.get("/inspections").json()["total"] == 0


@pytest.mark.parametrize("data", [b"", b"not an image", b"<svg></svg>", b"\x89PNG\r\n\x1a\n"])
def test_invalid_images_are_rejected_without_record(client, pair, data):
    response = client.post(
        "/inspect",
        data={"mode": "reference"},
        files={"file": ("bad.png", data), "reference": ("normal.png", pair[1])},
    )
    assert response.status_code == 422
    assert client.get("/inspections").json()["total"] == 0


def test_missing_reference_and_dimension_mismatch(client, pair):
    assert (
        client.post("/inspect", data={"mode": "reference"}, files={"file": ("x.png", pair[0])}).status_code
        == 422
    )
    small = png_bytes(np.zeros((64, 64, 3), dtype=np.uint8))
    response = client.post(
        "/inspect",
        data={"mode": "reference"},
        files={"file": ("x.png", pair[0]), "reference": ("ref.png", small)},
    )
    assert response.status_code == 422


def test_unavailable_model_returns_503(client, pair):
    for mode in ["yolo", "anomaly"]:
        response = client.post("/inspect", data={"mode": mode}, files={"file": ("x.png", pair[0])})
        assert response.status_code == 503
    assert client.get("/inspections").json()["total"] == 0


def test_upload_size_limits(client, settings):
    response = client.post("/inspect", files={"file": ("large.png", b"x" * (settings.max_upload_bytes + 1))})
    assert response.status_code == 413
    response = client.post(
        "/inspect", content=b"", headers={"Content-Length": str(settings.max_batch_bytes * 2)}
    )
    assert response.status_code == 413


def test_batch_keeps_successes_and_reports_bad_files(client, pair):
    response = client.post(
        "/inspect/batch",
        data={"mode": "reference"},
        files=[
            ("files", ("good.png", pair[0])),
            ("files", ("bad.png", b"bad")),
            ("reference", ("ref.png", pair[1])),
        ],
    )
    assert response.status_code == 200
    assert response.json()["succeeded"] == 1 and response.json()["failed"] == 1
    assert client.get("/inspections").json()["total"] == 1


def test_batch_count_limit(client, pair):
    response = client.post(
        "/inspect/batch",
        data={"mode": "reference"},
        files=[("files", (f"{i}.png", pair[0])) for i in range(11)],
    )
    assert response.status_code == 422


def test_review_kept_separate_and_persisted_after_restart(client, pair, settings):
    result = inspect_pair(client, pair)
    path = f"/inspections/{result['id']}/review"
    review = {
        "verdict": "missed_defect",
        "notes": "Independent review",
        "corrected_detections": [{"class_name": "open", "box": [1, 2, 10, 20]}],
    }
    response = client.post(path, json=review)
    assert response.status_code == 200
    assert response.json()["detections"] == result["detections"]
    with TestClient(create_app(settings)) as restarted:
        record = restarted.get("/inspections/" + result["id"]).json()
        assert record["review"]["notes"] == "Independent review"
        assert restarted.get(record["annotated_url"]).status_code == 200


@pytest.mark.parametrize("box", [[2, 2, 1, 1], [0, 0, 1000, 1000], [-1, 0, 20, 30]])
def test_invalid_review_box(client, pair, box):
    result = inspect_pair(client, pair)
    response = client.post(
        f"/inspections/{result['id']}/review",
        json={"verdict": "confirmed", "corrected_detections": [{"class_name": "open", "box": box}]},
    )
    assert response.status_code == 422


def test_export_quotes_filename_and_preserves_json(client, pair):
    result = inspect_pair(client, pair, filename="=formula.png")
    response = client.get("/exports/csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert rows[0]["filename"] == "'=formula.png"
    assert rows[0]["detection_count"] == "1"
    assert client.get("/exports/json").json()["items"][0]["id"] == result["id"]


def test_unknown_ids_invalid_filters_and_pagination(client):
    assert client.get("/inspections/missing").status_code == 404
    assert client.get("/inspections/missing/image").status_code == 404
    assert client.get("/inspections", params={"limit": 0}).status_code == 422
    assert client.get("/inspections", params={"outcome": "pass"}).status_code == 422
    assert client.get("/inspections", params={"class_name": "' OR 1=1 --"}).json()["total"] == 0
