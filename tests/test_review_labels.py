import hashlib
import io
import json
import sqlite3
import zipfile

import pytest

from core.storage import Store
from tests.conftest import inspect_pair


def test_review_events_append_and_latest_snapshot_exports_explicit_clean(client, pair):
    record = inspect_pair(client, pair)
    path = f"/inspections/{record['id']}/review"
    clean = {
        "verdict": "false_positive",
        "reviewer": "reviewer-1",
        "clean_status": "verified_clean",
        "labels_complete": True,
        "corrected_detections": [],
    }
    assert client.post(path, json=clean).status_code == 200
    assert (
        client.post(path, json={**clean, "reviewer": "reviewer-2", "notes": "second opinion"}).status_code
        == 200
    )
    events = client.get(f"/inspections/{record['id']}/reviews").json()["items"]
    assert [e["reviewer"] for e in events] == ["reviewer-2", "reviewer-1"]
    export = client.get("/labels/export").json()
    assert len(export["images"]) == 1 and export["annotations"] == []
    assert export["images"][0]["is_verified_clean"]
    assert export["images"][0]["review_event_id"] == events[0]["event_id"]
    package = client.get("/labels/export", params={"include_images": True})
    assert package.status_code == 200
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        coco = json.loads(archive.read("annotations.coco.json"))
        image = coco["images"][0]
        assert hashlib.sha256(archive.read(image["file_name"])).hexdigest() == image["export_image_sha256"]
    # An incomplete latest opinion removes eligibility, without erasing older labels.
    client.post(path, json={"verdict": "uncertain", "reviewer": "reviewer-3"})
    assert client.get("/labels/export").json()["images"] == []
    assert len(client.get(f"/inspections/{record['id']}/reviews").json()["items"]) == 3


@pytest.mark.parametrize(
    "body",
    [
        {"verdict": "confirmed", "clean_status": "verified_clean"},
        {"verdict": "uncertain", "clean_status": "verified_clean", "labels_complete": True},
        {"verdict": "confirmed", "clean_status": "defective", "labels_complete": True},
        {"verdict": "confirmed", "reviewer": "   "},
    ],
)
def test_incomplete_or_contradictory_clean_labels_rejected(client, pair, body):
    record = inspect_pair(client, pair)
    assert client.post(f"/inspections/{record['id']}/review", json=body).status_code == 422


def test_defect_coco_coordinates_and_no_automatic_clean_from_empty_review(client, pair):
    record = inspect_pair(client, pair)
    path = f"/inspections/{record['id']}/review"
    client.post(path, json={"verdict": "false_positive"})
    assert client.get("/labels/export").json()["images"] == []
    client.post(
        path,
        json={
            "verdict": "missed_defect",
            "clean_status": "defective",
            "labels_complete": True,
            "reviewer": "curator",
            "corrected_detections": [{"class_name": "hole_breakout", "box": [10, 20, 40, 60]}],
        },
    )
    coco = client.get("/labels/export").json()
    assert coco["annotations"][0]["bbox"] == [10, 20, 30, 40]
    name = next(c["name"] for c in coco["categories"] if c["id"] == coco["annotations"][0]["category_id"])
    assert name == "hole_breakout"


def test_legacy_review_migrates_once_and_events_are_immutable(client, pair, settings):
    record = inspect_pair(client, pair)
    with client.app.state.service.store.connect() as conn:
        conn.execute(
            "UPDATE inspections SET review=? WHERE id=?",
            (json.dumps({"verdict": "confirmed", "reviewed_at": "2026-01-01T00:00:00Z"}), record["id"]),
        )
    store = Store(settings.database)
    assert store.reviews(record["id"])[0]["origin"] == "legacy_snapshot"
    assert len(Store(settings.database).reviews(record["id"])) == 1
    with pytest.raises(sqlite3.IntegrityError), store.connect() as conn:
        conn.execute("UPDATE review_events SET reviewer='changed'")


def test_reviewed_clean_package_can_be_evaluated_without_inventing_labels(
    client, pair, tmp_path, monkeypatch
):
    import sys
    from types import SimpleNamespace

    from scripts import evaluate_clean_boards

    item = inspect_pair(client, pair)
    client.post(
        f"/inspections/{item['id']}/review",
        json={
            "verdict": "false_positive",
            "clean_status": "verified_clean",
            "labels_complete": True,
            "reviewer": "curator",
            "board_id": "fixture-only",
        },
    )
    package = client.get("/labels/export", params={"include_images": True})
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        # All package paths are backend-generated UUID names; no arbitrary archive input.
        archive.extractall(tmp_path)
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        evaluate_clean_boards,
        "YoloDetector",
        lambda path: SimpleNamespace(version="mock", predict=lambda image: []),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--reviewed-coco",
            str(tmp_path / "annotations.coco.json"),
            "--image-root",
            str(tmp_path),
            "--output",
            str(output),
        ],
    )
    evaluate_clean_boards.main()
    result = json.loads(output.read_text())
    assert result["metrics"]["images"] == 1 and result["metrics"]["false_alarm_rate"] == 0
