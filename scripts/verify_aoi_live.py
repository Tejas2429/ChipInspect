"""Check real AOI serving, persistence, exports, batching and UI integration."""

import argparse
import json
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

from core.calibration import filter_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("docs/aoi-live-verification.json"))
    args = parser.parse_args()
    base = "http://127.0.0.1:8017"
    ready = requests.get(base + "/ready", params={"mode": "aoi"}, timeout=60)
    assert ready.status_code == 200, ready.text
    assert len(ready.json()["supported_classes"]) == 5
    metadata = json.loads(Path("artifacts/models/aoi/metadata.json").read_text())
    if metadata.get("verifier"):
        assert ready.json()["patch_verifier"] is True
    validation = json.loads(
        Path(
            metadata.get("validation_predictions_path", "artifacts/aoi/validation-predictions.json")
        ).read_text()
    )
    positives = [
        r
        for r in validation
        if r["kind"] == "full" and filter_predictions(r["predictions"], metadata["class_thresholds"])
    ]
    assert len(positives) >= 3, "Need actual validation detections for serving verification"
    records = []
    for row in positives[:3]:
        response = requests.post(
            base + "/inspect",
            data={"mode": "aoi"},
            files={"file": (row["id"], Path(row["path"]).read_bytes(), "image/jpeg")},
            timeout=90,
        )
        response.raise_for_status()
        result = response.json()
        assert result["mode"] == "aoi" and result["outcome"] == "review_required"
        assert result["detections"] and all(p["class_id"] < 5 for p in result["detections"])
        if metadata.get("verifier"):
            assert result["thresholds"]["score_rule"] == metadata["verifier"]["score_rule"]
            assert all("verifier_score" in p and "detector_confidence" in p for p in result["detections"])
        persisted = requests.get(base + "/inspections/" + result["id"], timeout=30).json()
        assert persisted["model_version"] == result["model_version"]
        assert requests.get(base + result["annotated_url"], timeout=30).headers["content-type"] == "image/png"
        records.append(result)
    batch = requests.post(
        base + "/inspect/batch",
        data={"mode": "aoi"},
        files=[("files", (r["id"], Path(r["path"]).read_bytes(), "image/jpeg")) for r in positives[:2]],
        timeout=90,
    )
    assert batch.status_code == 200, batch.text
    for fmt in ["json", "csv"]:
        assert requests.get(base + "/exports/" + fmt, params={"mode": "aoi"}, timeout=30).status_code == 200
    bad = requests.post(
        base + "/inspect", data={"mode": "aoi"}, files={"file": ("bad.png", b"bad", "image/png")}, timeout=30
    )
    assert bad.status_code == 422
    assert (
        requests.post(
            base + "/inspections/" + records[0]["id"] + "/review",
            json={"verdict": "uncertain", "notes": "Automated AOI integration check, not ground truth"},
            timeout=30,
        ).status_code
        == 200
    )
    metrics = requests.get(base + "/metrics", timeout=30).text
    assert 'mode="aoi"' in metrics
    ui = AppTest.from_file(Path("ui/dashboard.py").resolve(), default_timeout=40)
    ui.session_state["results"] = [records[0]]
    ui.run()
    next(s for s in ui.selectbox if s.label == "Inspection method").set_value("aoi").run()
    assert not ui.exception
    next(r for r in ui.radio if r.label == "Workspace").set_value("History").run()
    assert not ui.exception and len(ui.dataframe) > 0
    next(r for r in ui.radio if r.label == "Workspace").set_value("System").run()
    assert not ui.exception
    report = {
        "ready": True,
        "real_model_positive_uploads": len(records),
        "model_version": records[0]["model_version"],
        "batch_exports_history_images_review_bad_upload_metrics": "passed",
        "aoi_ui_inspect_history_system": "passed",
        "inspection_ids": [r["id"] for r in records],
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
