import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from core.config import ROOT, Settings
from core.dataset import CLASSES


@pytest.mark.model
def test_real_trained_model_api_and_persistence(tmp_path):
    directory = ROOT / "artifacts/models/pcb"
    manifest_path = ROOT / "data/pcb/manifest.json"
    if not (directory / "metadata.json").exists() or not manifest_path.exists():
        pytest.skip("A calibrated trained PCB model and local validation data are required")
    settings = Settings(
        artifacts=tmp_path, model_dir=directory, anomaly_dir=ROOT / "artifacts/models/anomaly"
    )
    entry = json.loads(manifest_path.read_text())["splits"]["val"][0]
    upload = Path(entry["image"]).read_bytes()
    with TestClient(create_app(settings)) as client:
        assert client.get("/ready").status_code == 200
        response = client.post("/inspect", files={"file": ("validation.jpg", upload)}, data={"mode": "yolo"})
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["detections"], "No detections on selected validation example"
        assert result["model_version"].startswith("yolo-pcb-")
        for detection in result["detections"]:
            assert detection["class_name"] in CLASSES
            assert 0 <= detection["box"][0] < detection["box"][2] <= result["width"]
            assert 0 <= detection["box"][1] < detection["box"][3] <= result["height"]
            metadata = json.loads((directory / "metadata.json").read_text())
            if "class_thresholds" in metadata:
                assert detection["confidence"] >= metadata["class_thresholds"][detection["class_id"]]
            if metadata.get("verifier"):
                assert 0 <= detection["verifier_score"] <= 1 and "detector_confidence" in detection
        if client.get("/ready", params={"mode": "anomaly"}).status_code == 200:
            anomaly = client.post(
                "/inspect", files={"file": ("validation.jpg", upload)}, data={"mode": "anomaly"}
            )
            assert anomaly.status_code == 201, anomaly.text
            assert anomaly.json()["anomaly_score"] >= 0
            assert anomaly.json()["outcome"] == "review_required"
            assert client.get(anomaly.json()["annotated_url"]).status_code == 200
        inspection_id = result["id"]
    with TestClient(create_app(settings)) as restarted:
        record = restarted.get("/inspections/" + inspection_id)
        assert record.status_code == 200
        assert record.json()["model_version"] == result["model_version"]
        assert restarted.get(record.json()["annotated_url"]).status_code == 200
