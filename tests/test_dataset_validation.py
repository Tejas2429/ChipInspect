import copy
import hashlib

import pytest
from PIL import Image

from core.aoi_calibration import search
from core.checkpoint_selection import qualifies, select_checkpoint
from core.dataset_validation import replay_union, validate_splits


def row(identity="a", **fields):
    return {
        "id": identity,
        "sha256": hashlib.sha256(identity.encode()).hexdigest(),
        "group": identity,
        "kind": "full",
        "truth": [{"class_id": 0, "box": [1.0, 1.0, 3.0, 3.0]}],
        "width": 8,
        "height": 8,
        "is_clean": False,
        **fields,
    }


@pytest.mark.parametrize("field", ["sha256", "pixel_sha256", "group", "board_id", "capture_session"])
def test_rejects_cross_split_identity_leakage(field):
    a, b = row("a"), row("b")
    a[field] = b[field] = hashlib.sha256(b"x").hexdigest() if field == "sha256" else "shared"
    with pytest.raises(ValueError, match="leakage"):
        validate_splits({"train": [a], "test": [b]}, verify_files=False)


def test_integrity_dimensions_and_unknown_physical_independence(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    a = row(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result = validate_splits({"train": [a]})
    assert result["group_disjoint"] and not result["physical_board_identity_complete"]
    a["width"] = 9
    with pytest.raises(ValueError, match="dimensions"):
        validate_splits({"train": [a]})
    a["width"] = 8
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        validate_splits({"train": [a]})


@pytest.mark.parametrize("box", [[1, 1, 0, 3], [0, 0, 9, 3], [0, float("nan"), 3, 3], [0, 0, 3]])
def test_invalid_annotations_fail_before_training(box):
    a = row(truth=[{"class_id": 0, "box": box}])
    with pytest.raises(ValueError):
        validate_splits({"train": [a]}, verify_files=False)


def test_empty_annotations_do_not_certify_clean_boards_or_roi_proxies():
    a = row(truth=[])
    assert validate_splits({"train": [a]}, verify_files=False)["splits"]["train"]["verified_clean"] == 0
    a.update(kind="roi_proxy", is_clean=True, label_source="arbitrary")
    with pytest.raises(ValueError, match="Clean label"):
        validate_splits({"train": [a]}, verify_files=False)
    a.update(kind="verified_clean", all_truth=[{"class_name": "unsupported_native_defect"}])
    with pytest.raises(ValueError, match="Clean label"):
        validate_splits({"train": [a]}, verify_files=False)


def test_decoded_pixel_duplicates_are_detected_despite_different_file_bytes(tmp_path):
    first, second = tmp_path / "first.png", tmp_path / "second.bmp"
    Image.new("RGB", (8, 8), "blue").save(first)
    Image.new("RGB", (8, 8), "blue").save(second)
    a = row("a", path=str(first), sha256=hashlib.sha256(first.read_bytes()).hexdigest())
    b = row("b", path=str(second), sha256=hashlib.sha256(second.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="decoded pixel"):
        validate_splits({"train": [a], "test": [b]})


def test_frozen_full_replay_keeps_original_examples_and_excludes_old_test_groups():
    import json
    from pathlib import Path

    path = Path("data/aoi_full_replay/manifest.json")
    if not path.exists():
        pytest.skip("Local full replay data absent")
    manifest = json.loads(path.read_text())
    original = json.loads(Path("data/aoi/manifest.json").read_text())["splits"]["train"]
    assert {r["sha256"] for r in original} <= {r["sha256"] for r in manifest["splits"]["train"]}
    final = {r["group"] for r in manifest["splits"]["test"]}
    for previous in manifest["protocol"]["prior_manifest_sha256"]:
        old = json.loads(Path(previous).read_text())
        assert not final & {r["group"] for rs in old["splits"].values() for r in rs}


def test_replay_keeps_every_old_example_and_rejects_conflicting_labels():
    original = [row("a"), row("b")]
    merged = replay_union(original, [row("a"), row("c")])
    assert [r["id"] for r in merged] == ["a", "b", "c"]
    conflict = row("a", truth=[])
    with pytest.raises(ValueError, match="Conflicting"):
        replay_union(original, [conflict])
    with pytest.raises(ValueError, match="Conflicting"):
        replay_union(original, [row("a", is_clean=True)])


def test_exif_rotation_requires_explicit_label_normalization(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (8, 10), "red").save(path, exif=exif)
    sample = row(path=str(path), width=8, height=10, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="EXIF orientation"):
        validate_splits({"train": [sample]})


def counts(tp=10, fp=10, images=10, **extra):
    return {
        "tp": tp,
        "fp": fp,
        "fn": 30 - tp,
        "images": images,
        "fp_flagged_full_images": fp,
        "roi_proxy_images": 5,
        "roi_proxy_flags": 0,
        **extra,
    }


def test_checkpoint_selection_rejects_high_ap_with_excess_false_alarms():
    clean = {"images": 10, "flagged_images": 0, "false_boxes": 0}
    good = {"candidate_id": "epoch1", "metrics": counts(12, 7), "clean": clean, "map50": 0.4}
    bad = {"candidate_id": "epoch2", "metrics": counts(20, 9), "clean": clean, "map50": 0.9}
    assert select_checkpoint([bad, good], counts(), clean)["candidate_id"] == "epoch1"
    assert select_checkpoint([bad], counts(), clean) is None
    different = copy.deepcopy(good)
    different["clean"]["images"] = 11
    with pytest.raises(ValueError, match="same evaluation"):
        select_checkpoint([different], counts(), clean)


def test_no_increase_contract_is_distinct_from_optional_twenty_percent_margin():
    reference = {
        "tp": 409,
        "fp": 46,
        "fn": 705,
        "images": 1024,
        "fp_flagged_full_images": 40,
        "roi_proxy_images": 412,
        "roi_proxy_flags": 0,
    }
    candidate = {**reference, "tp": 413, "fn": 701, "fp": 43}
    clean = {"images": 100, "flagged_images": 0, "false_boxes": 0}
    assert qualifies(candidate, clean, reference, clean, factor=1.0)
    assert not qualifies(candidate, clean, reference, clean, factor=0.8)
    assert not qualifies({**candidate, "fp": 47}, clean, reference, clean, factor=1.0)
    assert not qualifies({**candidate, "fp_flagged_full_images": 41}, clean, reference, clean, factor=1.0)


def test_fine_threshold_grid_can_recover_recall_without_extra_false_boxes():
    truth = [{"class_id": 0, "box": [0, 0, 5, 5]}, {"class_id": 0, "box": [8, 0, 13, 5]}]
    predictions = [{**g, "confidence": 0.511} for g in truth] + [
        {"class_id": 0, "box": [20, 0, 25, 5], "confidence": 0.506}
    ]
    rows = [{"kind": "full", "truth": truth, "predictions": predictions, "is_clean": False}]
    reference = {"fp": 0, "fp_flagged_full_images": 0}
    _, coarse = search(rows, reference, factor=1)
    _, fine = search(rows, reference, factor=1, grid=[0.51, 0.525, 1.0])
    assert coarse["tp"] == 0 and fine["tp"] == 2 and fine["fp"] == 0
    with pytest.raises(ValueError, match="Threshold grid"):
        search(rows, reference, grid=[float("nan")])


@pytest.mark.parametrize("field,value", [("roi_proxy_flags", 1), ("fp_flagged_full_images", 9), ("tp", 10)])
def test_all_acceptance_constraints_must_pass(field, value):
    clean = {"images": 10, "flagged_images": 0, "false_boxes": 0}
    candidate = counts(12, 7)
    candidate[field] = value
    if field == "tp":
        candidate["fn"] = 20
    assert not qualifies(candidate, clean, counts(), clean)
    assert not qualifies(counts(12, 7), {**clean, "flagged_images": 1, "false_boxes": 1}, counts(), clean)
