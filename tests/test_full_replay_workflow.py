import json
from pathlib import Path

import pytest
import yaml

from scripts import full_replay
from scripts.prepare_full_replay import CONFIG
from scripts.recover_aoi import digest


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_final_data_never_inferred_without_qualified_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(full_replay, "COMPARISON", tmp_path / "absent.json")
    monkeypatch.setattr(
        full_replay, "read", lambda p: {"validation_gain": False, "final_evaluation_allowed": False}
    )
    monkeypatch.setattr(
        full_replay, "predict_rows", lambda *a, **kw: pytest.fail("Final inputs must stay sealed")
    )
    with pytest.raises(ValueError, match="remain sealed"):
        full_replay.test()


def test_cached_predictions_and_checkpoint_bytes_are_integrity_checked(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    checkpoint = Path("runs/aoi_full_replay/weights/epoch0.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"immutable checkpoint")
    put(full_replay.ROOT / "manifest.json", {})
    put(full_replay.BASE / "metadata.json", {})
    put("data/external/visa_clean/manifest.json", {})
    directory = Path("artifacts/models/aoi_full_replay_epoch0_raw")
    put(directory / "metadata.json", {"sha256": digest(checkpoint)})
    (directory / "best.pt").write_bytes(checkpoint.read_bytes())
    cache = full_replay.CACHE / "epoch0-raw-val.json"
    put(cache, [])
    key = {
        "checkpoint_sha256": digest(checkpoint),
        "manifest_sha256": digest(full_replay.ROOT / "manifest.json"),
        "baseline_metadata_sha256": digest(full_replay.BASE / "metadata.json"),
        "clean_development_manifest_sha256": digest("data/external/visa_clean/manifest.json"),
    }
    put(
        full_replay.CACHE / "epoch0-cache-integrity.json",
        {
            "key": key,
            "raw_metadata_sha256": digest(directory / "metadata.json"),
            "files": {str(cache): digest(cache)},
        },
    )
    assert full_replay.cache_checkpoint(checkpoint, {}, {}, None) == directory
    cache.write_text('["changed"]')
    with pytest.raises(ValueError, match="cache changed"):
        full_replay.cache_checkpoint(checkpoint, {}, {}, None)
    cache.write_text("[]")
    (directory / "best.pt").write_bytes(b"tampered checkpoint")
    with pytest.raises(ValueError, match="different frozen experiment"):
        full_replay.cache_checkpoint(checkpoint, {}, {}, None)


def test_ap_best_is_insufficient_when_epoch_checkpoints_are_missing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    put(full_replay.BASE / "metadata.json", {})
    (full_replay.BASE / "best.pt").write_bytes(b"base")
    manifest = {
        "protocol": {
            "configuration": CONFIG,
            "baseline_metadata_sha256": digest(full_replay.BASE / "metadata.json"),
            "baseline_weights_sha256": digest(full_replay.BASE / "best.pt"),
        }
    }
    put(full_replay.ROOT / "manifest.json", manifest)
    put(
        "docs/full-replay-dataset-audit.json", {"manifest_sha256": digest(full_replay.ROOT / "manifest.json")}
    )
    put("docs/full-replay-pixel-audit.json", {"decoded_pixel_leakage_checked": True, "group_disjoint": True})
    full_replay.RUN.mkdir(parents=True)
    (full_replay.RUN / "args.yaml").write_text(yaml.safe_dump(CONFIG))
    (full_replay.RUN / "results.csv").write_text("epoch\n1\n2\n3\n4\n")
    (full_replay.RUN / "weights").mkdir()
    (full_replay.RUN / "weights/best.pt").write_bytes(b"AP winner")
    with pytest.raises(ValueError, match="Every epoch"):
        full_replay.verify_training(manifest)
