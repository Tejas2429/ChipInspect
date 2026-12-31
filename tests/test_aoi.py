import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.images import decode_image, png_bytes
from core.inference import YoloDetector
from scripts.fit_aoi_threshold import select_threshold
from scripts.prepare_aoi import normal_crop


def test_roi_proxy_excludes_all_source_defect_types():
    image = np.full((226, 226, 3), 100, dtype=np.uint8)
    image[::2] = 200
    assert normal_crop(image, [{"native_class": "HB", "box": [0, 0, 226, 226]}], "fixed") is None
    crop = normal_crop(image, [], "fixed")
    assert crop.shape == (96, 96, 3)
    assert np.array_equal(crop, normal_crop(image, [], "fixed"))


def test_threshold_selection_uses_joint_false_alarm_constraints():
    base = {
        "precision": 0.8,
        "false_boxes_per_image": 0.08,
        "roi_proxy_flag_rate": 0.04,
        "recall": 0.5,
        "f2": 0.54,
    }
    sweep = {
        "0.2": {**base, "recall": 0.9, "roi_proxy_flag_rate": 0.2},
        "0.5": base,
        "0.7": {**base, "recall": 0.4, "precision": 0.95},
    }
    assert select_threshold(sweep) == ("0.5", True)
    assert select_threshold({"0.2": sweep["0.2"]}) == ("0.2", False)


def test_aoi_never_returns_untrained_pin_hole_class():
    detector = YoloDetector.__new__(YoloDetector)
    detector.lock = threading.Lock()
    detector.metadata = {}
    detector.imgsz = 320
    detector.class_thresholds = [0.5] * 5 + [1.0]
    detector.verifier = None
    detector.supported_classes = list(range(5))
    boxes = [
        SimpleNamespace(cls=np.array(i), conf=np.array(0.9), xyxy=np.array([[1, 2, 10, 20]])) for i in [0, 5]
    ]
    detector.model = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(boxes=boxes)])
    assert [p["class_id"] for p in detector.predict(np.zeros((226, 226, 3), dtype=np.uint8), raw=True)] == [0]


def test_aoi_api_keeps_review_and_records_mode(client):
    client.app.state.service.aoi = SimpleNamespace(
        predict=lambda image: [
            {"class_id": 0, "class_name": "open", "box": [10, 10, 20, 20], "confidence": 0.9}
        ],
        version="aoi-test",
        verifier=None,
        metadata={"classes": ["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole"]},
        class_thresholds=[0.5] * 5 + [1.0],
    )
    image = png_bytes(np.full((226, 226, 3), [200, 120, 80], dtype=np.uint8))
    response = client.post("/inspect", data={"mode": "aoi"}, files={"file": ("aoi.png", image, "image/png")})
    assert response.status_code == 201
    result = response.json()
    assert result["mode"] == "aoi" and result["outcome"] == "review_required"
    assert result["detections"][0]["class_name"] == "open"
    assert not any("binarized" in message for message in result["warnings"])
    assert client.get("/inspections", params={"mode": "aoi"}).json()["total"] == 1


def test_aoi_unavailable_is_explicit(client):
    assert client.get("/ready", params={"mode": "aoi"}).status_code == 503
    response = client.post(
        "/inspect",
        data={"mode": "aoi"},
        files={"file": ("aoi.png", png_bytes(np.zeros((226, 226, 3), dtype=np.uint8)), "image/png")},
    )
    assert response.status_code == 503


def test_fresh_aoi_groups_exclude_previous_test_and_training():
    path = Path("data/aoi/manifest.json")
    if not path.exists():
        pytest.skip("AOI data not installed")
    manifest = json.loads(path.read_text())
    previous = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    groups = {key: {r["group"] for r in rows} for key, rows in manifest["splits"].items()}
    assert not groups["train"] & groups["val"]
    assert not groups["test"] & (
        groups["train"] | groups["val"] | {r["group"] for r in previous["selected"]["sealed_test"]}
    )
    full = [r for r in manifest["splits"]["test"] if r["kind"] == "full"]
    assert len(full) == 512
    assert {g["class_id"] for r in full for g in r["truth"]} == set(range(5))
    assert not any(r["is_clean"] for r in manifest["splits"]["test"])
    hashes = {key: {r["sha256"] for r in rows} for key, rows in manifest["splits"].items()}
    assert not (
        hashes["train"] & hashes["val"] or hashes["train"] & hashes["test"] or hashes["val"] & hashes["test"]
    )
    for rows in manifest["splits"].values():
        full_by_id = {r["id"]: r for r in rows if r["kind"] == "full"}
        for roi in [r for r in rows if r["kind"] == "roi_proxy"][:3]:
            source = full_by_id[roi["id"].removesuffix("-roi")]
            crop = normal_crop(
                decode_image(Path(source["path"]).read_bytes()), source["all_truth"], source["sha256"]
            )
            assert hashlib.sha256(png_bytes(crop)).hexdigest() == roi["sha256"]
