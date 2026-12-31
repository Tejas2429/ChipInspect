import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.aoi_calibration import measured, search
from core.clean_evaluation import clean_metrics
from core.dataset import CLASSES


@pytest.mark.parametrize("entrypoint", ["cache", "calibrate"])
def test_legacy_offline_entrypoints_use_bounded_image_loading(tmp_path, monkeypatch, entrypoint):
    data = tmp_path / "data"
    calls = []
    for part in ["images/val", "labels/val"]:
        (data / part).mkdir(parents=True)
    for index in range(5):
        (data / f"images/val/{index}.jpg").write_bytes(b"fake-image")
        (data / f"labels/val/{index}.txt").write_text("")
    (data / "manifest.json").write_text("{}")
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"mock-checkpoint")

    class FakeModel:
        names = dict(enumerate(CLASSES))

        def predict(self, paths, **kwargs):
            assert len(paths) <= 2 and kwargs["stream"] is False
            calls.append(list(paths))
            return [SimpleNamespace(path=p, orig_shape=(32, 32), boxes=[]) for p in paths]

    monkeypatch.setitem(
        sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda path: FakeModel(), __version__="test")
    )
    if entrypoint == "cache":
        from scripts.cache_predictions import main

        args = [
            "cache",
            "--model",
            str(weights),
            "--data",
            str(data),
            "--split",
            "val",
            "--batch",
            "2",
            "--output",
            str(tmp_path / "cache.jsonl"),
        ]
    else:
        from scripts.calibrate import main

        args = [
            "calibrate",
            "--weights",
            str(weights),
            "--data",
            str(data),
            "--batch",
            "2",
            "--output",
            str(tmp_path / "model"),
        ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert [len(c) for c in calls] == [2, 2, 1]


def test_clean_evaluation_never_accepts_roi_proxies_and_discloses_uncertainty():
    rows = [
        {
            "kind": "verified_clean",
            "is_clean": True,
            "truth": [],
            "label_source": "author-normal",
            "predictions": [],
        }
        for _ in range(40)
    ]
    result = clean_metrics(rows)
    assert result["false_alarm_rate"] == 0 and result["wilson_95_interval"][1] > 0
    with pytest.raises(ValueError):
        clean_metrics([{**rows[0], "kind": "roi_proxy"}])
    with pytest.raises(ValueError):
        clean_metrics([{**rows[0], "label_source": ""}])
    assert clean_metrics([])["false_alarm_rate"] is None


def test_threshold_search_bounds_union_of_external_clean_flags():
    rows = []
    clean = []
    for c in range(2):
        box = [0, 0, 10, 10]
        p = {"class_id": c, "box": box, "confidence": 0.35}
        rows.append(
            {"kind": "full", "is_clean": False, "truth": [{"class_id": c, "box": box}], "predictions": [p]}
        )
        clean.append({"predictions": [p]})
    reference = measured(rows, [0.4] * 5 + [1.0])
    thresholds, result = search(rows, reference, clean_rows=clean, clean_budget=1)
    assert result["tp"] == 1
    assert (
        sum(any(p["confidence"] >= thresholds[p["class_id"]] for p in r["predictions"]) for r in clean) == 1
    )


def test_next_batch_final_excludes_all_prior_training_validation_and_tests():
    path = Path("data/aoi_next_batch/manifest.json")
    if not path.exists():
        pytest.skip("Next-batch data unavailable")
    current = json.loads(path.read_text())
    groups = {r["group"] for r in current["splits"]["test"]}
    assert len(current["splits"]["test"]) == 512
    assert not groups & {r["group"] for r in current["splits"]["train"] + current["splits"]["val"]}
    for name in ["aoi", "aoi_recall_v2", "aoi_verifier_v3"]:
        old = json.loads(Path(f"data/{name}/manifest.json").read_text())
        assert not groups & {r["group"] for r in old["splits"]["test"]}
    old = json.loads(Path("data/aoi/manifest.json").read_text())
    assert not groups & {r["group"] for r in old["splits"]["train"]}


def test_actual_clean_pcb_manifest_matches_author_labels_and_layout_split():
    root = Path("data/external/visa_clean")
    path = root / "manifest.json"
    if not path.exists():
        pytest.skip("VisA clean subset not installed")
    source = json.loads(path.read_text())
    payload = (root / "author-split.csv").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == source["author_csv_sha256"]
    with (root / "author-split.csv").open(newline="") as stream:
        author = {r["image"]: r for r in csv.DictReader(stream) if r.get("image")}
    val, test = source["splits"]["val"], source["splits"]["test"]
    assert len(val) == len(test) == 100
    assert {r["category"] for r in val} == {"pcb1", "pcb2"}
    assert {r["category"] for r in test} == {"pcb3", "pcb4"}
    assert not {r["sha256"] for r in val} & {r["sha256"] for r in test}
    for row in val + test:
        assert author[row["id"]]["label"] == "normal"
        assert row["is_clean"] and not row["truth"] and row["kind"] == "verified_clean"
        assert hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"]
