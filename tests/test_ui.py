import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import requests
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def ui_server(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ui-api")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "CHIPINSPECT_ARTIFACTS": str(directory),
        "CHIPINSPECT_MODEL_DIR": str(directory / "missing"),
        "CHIPINSPECT_ANOMALY_DIR": str(directory / "missing-anomaly"),
        "CHIPINSPECT_AOI_MODEL_DIR": str(directory / "missing-aoi"),
    }
    with (directory / "server.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdout=log,
            stderr=log,
        )
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                try:
                    if requests.get(url + "/health", timeout=1).ok:
                        break
                except requests.RequestException:
                    pass
                if process.poll() is not None:
                    raise AssertionError((directory / "server.log").read_text())
                time.sleep(0.1)
            else:
                raise AssertionError("UI test API did not become ready")
            yield url
        finally:
            # A Windows venv launcher may spawn an interpreter child; don't leak test servers.
            try:
                children = psutil.Process(process.pid).children(recursive=True)
                for child in children:
                    child.terminate()
                psutil.wait_procs(children, timeout=10)
            except psutil.NoSuchProcess:
                pass
            process.terminate()
            process.wait(timeout=15)


def test_ui_inspect_history_review_and_system(ui_server, monkeypatch, pair):
    monkeypatch.setenv("CHIPINSPECT_API_URL", ui_server)
    response = requests.post(
        ui_server + "/inspect",
        data={"mode": "reference"},
        files={"file": ("test.png", pair[0]), "reference": ("ref.png", pair[1])},
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()
    ui = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/dashboard.py", default_timeout=40)
    ui.session_state["results"] = [result]
    ui.run()
    assert not ui.exception, [e.message for e in ui.exception]
    assert ui.title[0].value == "Every detail deserves inspection."
    assert any(metric.value == "1" for metric in ui.metric)
    next(r for r in ui.radio if r.label == "Workspace").set_value("History").run()
    assert not ui.exception
    assert len(ui.dataframe) >= 1
    ui.text_area[0].set_value("UI review integration check")
    review_button = next(button for button in ui.button if button.label == "Save review")
    review_button.click().run()
    assert not ui.exception
    assert (
        requests.get(ui_server + f"/inspections/{result['id']}", timeout=10).json()["review"]["notes"]
        == "UI review integration check"
    )
    next(r for r in ui.radio if r.label == "Workspace").set_value("System").run()
    assert not ui.exception
    assert any("Unavailable" in item.value for item in ui.markdown)


def test_ui_offline_message(monkeypatch):
    monkeypatch.setenv("CHIPINSPECT_API_URL", "http://127.0.0.1:1")
    ui = AppTest.from_file(Path(__file__).resolve().parents[1] / "ui/dashboard.py", default_timeout=30).run()
    assert not ui.exception
    assert any("offline" in error.value for error in ui.error)
