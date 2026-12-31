import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from core.config import Settings
from core.images import png_bytes


@pytest.fixture
def settings(tmp_path):
    return Settings(
        artifacts=tmp_path / "artifacts",
        model_dir=tmp_path / "missing",
        anomaly_dir=tmp_path / "anomaly",
        aoi_dir=tmp_path / "missing-aoi",
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as value:
        yield value


@pytest.fixture
def pair():
    normal = np.zeros((128, 128, 3), dtype=np.uint8)
    normal[20:100, 20:40] = 255
    inspected = normal.copy()
    inspected[50:65, 20:40] = 0
    return png_bytes(inspected), png_bytes(normal)


def inspect_pair(client, pair, filename="board.png"):
    inspected, normal = pair
    response = client.post(
        "/inspect",
        data={"mode": "reference"},
        files={"file": (filename, inspected, "image/png"), "reference": ("normal.png", normal, "image/png")},
    )
    assert response.status_code == 201, response.text
    return response.json()
