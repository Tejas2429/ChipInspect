import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "artifacts" / "ultralytics"))


@dataclass
class Settings:
    artifacts: Path = field(
        default_factory=lambda: Path(os.getenv("CHIPINSPECT_ARTIFACTS", ROOT / "artifacts"))
    )
    model_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHIPINSPECT_MODEL_DIR", ROOT / "artifacts/models/pcb"))
    )
    anomaly_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHIPINSPECT_ANOMALY_DIR", ROOT / "artifacts/models/anomaly"))
    )
    aoi_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHIPINSPECT_AOI_MODEL_DIR", ROOT / "artifacts/models/aoi"))
    )
    max_upload_bytes: int = 8 * 1024 * 1024
    max_pixels: int = 12_000_000
    max_batch: int = 10
    max_batch_bytes: int = 32 * 1024 * 1024

    @property
    def database(self):
        return self.artifacts / "inspections.sqlite3"
