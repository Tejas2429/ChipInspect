"""Second, explicitly reported recovery round using only high verifier scores."""

import argparse
import json
import shutil
from pathlib import Path

from core.aoi_calibration import measured
from core.calibration import filter_predictions
from core.images import decode_image, png_bytes
from core.inference import YoloDetector
from scripts.prepare_aoi import normal_crop
from scripts.recover_aoi import BASE, digest, read, write_new
from scripts.select_next_batch import flags, predict_rows

ROOT = Path("data/aoi_conservative")
CACHE = Path("artifacts/aoi_conservative")
TARGET = Path("artifacts/models/aoi_conservative")
RULE = {"class_ids": [0, 2], "min_verifier_score": 0.95, "detector_weight": 0.25}
PREFIX = "docs/aoi-conservative"


def boosted(rows):
    result = []
    for row in rows:
        predictions = []
        for prediction in row["predictions"]:
            p = dict(prediction)
            if p["class_id"] in RULE["class_ids"] and p["verifier_score"] >= RULE["min_verifier_score"]:
                p["confidence"] = max(
                    p["confidence"], p["detector_confidence"] ** 0.25 * p["verifier_score"] ** 0.75
                )
            predictions.append(p)
        result.append({**row, "predictions": predictions})
    return result


def prepare():
    if (ROOT / "manifest.json").exists():
        raise RuntimeError("Second final allocation already frozen")
    used = set()
    prior = {}
    for path in Path("data").glob("aoi*/manifest.json"):
        prior[str(path)] = digest(path)
        used.update(r["group"] for rows in read(path)["splits"].values() for r in rows)
    source = read("data/external/dspcbsd/manifest.json")
    used.update(r["group"] for rows in source["selected"].values() for r in rows)
    fresh = [r for r in source["partitions"]["diagnostic"] if r["group"] not in used][:512]
    assert len(fresh) == 512 and not {r["group"] for r in fresh} & used
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "proxies").mkdir(exist_ok=True)
    records = []
    for index, row in enumerate(fresh):
        assert digest(row["path"]) == row["sha256"]
        records.append({**row, "kind": "full"})
        crop = normal_crop(decode_image(Path(row["path"]).read_bytes()), row["all_truth"], row["sha256"])
        if crop is not None:
            path = ROOT / "proxies" / f"{index:04d}.png"
            path.write_bytes(png_bytes(crop))
            records.append(
                {
                    "id": row["id"] + "-roi",
                    "path": str(path.resolve()),
                    "sha256": digest(path),
                    "truth": [],
                    "kind": "roi_proxy",
                    "is_clean": False,
                    "group": row["group"],
                }
            )
    clean_path = Path("data/external/visa_conservative/manifest.json")
    clean = read(clean_path)
    for earlier in ["visa_clean", "visa_recovery"]:
        old = [r for rs in read(f"data/external/{earlier}/manifest.json")["splits"].values() for r in rs]
        new = clean["splits"]["test"]
        assert not {r["id"] for r in old} & {r["id"] for r in new}
        assert not {r["sha256"] for r in old} & {r["sha256"] for r in new}
    meta = read(BASE / "metadata.json")
    val = read(meta["validation_predictions_path"])
    scored = boosted(val)
    reference, candidate = measured(val, meta["class_thresholds"]), measured(scored, meta["class_thresholds"])
    clean_val = read("artifacts/next_batch/baseline-clean-val.json")
    assert candidate["tp"] > reference["tp"] and all(
        candidate[k] <= reference[k] for k in ["fp", "fp_flagged_full_images", "roi_proxy_flags"]
    )
    assert (
        flags(boosted(clean_val), meta["class_thresholds"])["flagged_images"]
        <= flags(clean_val, meta["class_thresholds"])["flagged_images"]
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    write_new(CACHE / "val.json", scored)
    shutil.copytree(BASE, TARGET)
    meta["verifier"] = {
        **meta["verifier"],
        "high_verifier_boost": RULE,
        "score_rule": "sqrt(detector_confidence * verifier_probability), with a monotonic .25/.75 boost only for open/mousebite verifier score >= .95; uncalibrated ranking",
    }
    meta.update(
        operating_metrics=candidate,
        validation_predictions_path=str(CACHE / "val.json"),
        validation_sweep={"conservative_rule": RULE, "metrics": candidate, "baseline": reference},
        selection_constraints_met=True,
        recovery_operation="conservative_high_verifier",
        recovery_selection_path=PREFIX + "-selection.json",
    )
    (TARGET / "metadata.json").write_text(json.dumps(meta, indent=2))
    (TARGET / "verifier.json").write_text(json.dumps(meta["verifier"], indent=2))
    manifest = {
        "splits": {"val": read("data/aoi_verifier_v3/manifest.json")["splits"]["val"], "test": records},
        "clean_manifest": str(clean_path),
        "clean_manifest_sha256": digest(clean_path),
        "prior_manifest_sha256": prior,
        "previous_failed_comparison_sha256": digest("docs/aoi-recovery-comparison.json"),
        "protocol": "After explicitly failed first recovery round, use existing validation only to add a monotonic score boost for classes open/mousebite with existing verifier >=.95, detector weight .25. Retain accepted YOLO, verifier, class thresholds, and all original selected detections. Validation adds four TP, zero false boxes/images/ROI/clean flags. Reserve 512 previously unused diagnostic-role groups BEFORE inference, excluding ALL previous training, validation and tests, plus another 100 unseen VisA normals. Same collection, physical board identity unavailable. Freeze now, compare once, require TP gain with no increase in FP boxes/images, ROI flags, and external-clean flags/boxes. Report BOTH final rounds; never tune on either final result.",
    }
    write_new(ROOT / "manifest.json", manifest)
    model = YoloDetector(TARGET)
    # Exercise actual boost decisions, including examples absent from old selected boxes.
    examples = [
        r
        for old, r in zip(val, scored, strict=True)
        if len(filter_predictions(r["predictions"], model.class_thresholds))
        > len(filter_predictions(old["predictions"], model.class_thresholds))
    ]
    assert examples
    for row in examples:
        actual = model.predict(decode_image(Path(row["path"]).read_bytes()))
        expected = filter_predictions(row["predictions"], model.class_thresholds)
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert (
                a["box"] == b["box"]
                and a["class_id"] == b["class_id"]
                and abs(a["confidence"] - b["confidence"]) < 1e-10
            )
    write_new(
        PREFIX + "-selection.json",
        {
            "validation_gain": True,
            "baseline": reference,
            "candidate": candidate,
            "rule": RULE,
            "manifest_sha256": digest(ROOT / "manifest.json"),
            "candidate_metadata_sha256": digest(TARGET / "metadata.json"),
            "baseline_metadata_sha256": digest(BASE / "metadata.json"),
            "actual_rescue_parity_images": len(examples),
        },
    )
    print(
        {
            "fresh_full": len(fresh),
            "val_tp_gain": candidate["tp"] - reference["tp"],
            "rescue_parity_images": len(examples),
        },
        flush=True,
    )


def test():
    if Path(PREFIX + "-comparison.json").exists():
        raise RuntimeError("Second final comparison already completed")
    selection = read(PREFIX + "-selection.json")
    assert digest(ROOT / "manifest.json") == selection["manifest_sha256"]
    assert digest(TARGET / "metadata.json") == selection["candidate_metadata_sha256"]
    assert digest(BASE / "metadata.json") == selection["baseline_metadata_sha256"]
    manifest = read(ROOT / "manifest.json")
    assert digest(manifest["clean_manifest"]) == manifest["clean_manifest_sha256"]
    report = {}
    for name, directory in [("current", BASE), ("recovered", TARGET)]:
        model = YoloDetector(directory)
        rows = predict_rows(model, manifest["splits"]["test"], name + " second final AOI")
        normals = predict_rows(
            model, read(manifest["clean_manifest"])["splits"]["test"], name + " second final clean"
        )
        write_new(CACHE / f"fresh-{name}.json", rows)
        write_new(CACHE / f"fresh-clean-{name}.json", normals)
        report[name] = {
            "metrics": measured(rows, model.class_thresholds),
            "clean": flags(normals, model.class_thresholds),
            "model_version": model.version,
            "metadata_sha256": digest(directory / "metadata.json"),
        }
    old, new = report["current"], report["recovered"]
    report["accepted"] = (
        new["metrics"]["tp"] > old["metrics"]["tp"]
        and all(
            new["metrics"][k] <= old["metrics"][k]
            for k in ["fp", "fp_flagged_full_images", "roi_proxy_flags"]
        )
        and all(new["clean"][k] <= old["clean"][k] for k in ["flagged_images", "false_boxes"])
    )
    report["selection_sha256"] = digest(PREFIX + "-selection.json")
    write_new(PREFIX + "-comparison.json", report)
    print(
        {
            "accepted": report["accepted"],
            "current_tp_fp": [old["metrics"]["tp"], old["metrics"]["fp"]],
            "recovered_tp_fp": [new["metrics"]["tp"], new["metrics"]["fp"]],
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "test"])
    globals()[parser.parse_args().phase]()
