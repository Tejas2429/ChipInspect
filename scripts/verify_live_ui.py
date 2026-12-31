"""Render the actual deployed detector's result through Streamlit's supported test interface."""

import json
import os
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest


def main():
    base = os.getenv("CHIPINSPECT_API_URL", "http://127.0.0.1:8017")
    entry = json.loads(Path("data/pcb/manifest.json").read_text())["splits"]["val"][0]
    response = requests.post(
        base + "/inspect",
        data={"mode": "yolo"},
        files={"file": ("validation.jpg", Path(entry["image"]).read_bytes())},
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    ui = AppTest.from_file(Path("ui/dashboard.py").resolve(), default_timeout=30)
    ui.session_state["results"] = [result]
    ui.run()
    assert not ui.exception, [error.message for error in ui.exception]
    assert next(s for s in ui.selectbox if s.label == "Inspection method").value == "yolo"
    assert any(m.value == str(len(result["detections"])) for m in ui.metric)
    next(r for r in ui.radio if r.label == "Workspace").set_value("History").run()
    assert not ui.exception and len(ui.dataframe) > 0
    next(r for r in ui.radio if r.label == "Workspace").set_value("System").run()
    assert not ui.exception
    report = {
        "real_deployed_result": True,
        "inspect_history_system_rendered": True,
        "version": result["model_version"],
        "detections": len(result["detections"]),
    }
    Path("docs/live-ui-verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
