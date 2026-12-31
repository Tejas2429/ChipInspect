"""One-shot paired AOI and independent normal-PCB checks after selection freezes."""

import hashlib
import json
from pathlib import Path

from core.aoi_calibration import measured
from core.average_precision import average_precision
from core.calibration import filter_predictions
from core.clean_evaluation import clean_metrics
from core.inference import YoloDetector
from scripts.select_next_batch import predict_rows


def main():
    output = Path("docs/next-batch-comparison.json")
    if output.exists():
        raise RuntimeError("Fresh comparison must not be overwritten")
    selection = json.loads(Path("docs/next-batch-selection.json").read_text())
    path = Path("data/aoi_next_batch/evaluation-manifest.json")
    manifest = json.loads(path.read_text())
    candidate = Path("artifacts/models/aoi_next_batch")
    baseline = Path("artifacts/models/aoi_next_batch_baseline")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == selection["manifest_sha256"]
    assert (
        hashlib.sha256((candidate / "metadata.json").read_bytes()).hexdigest()
        == selection["candidate_metadata_sha256"]
    )
    assert (
        hashlib.sha256((baseline / "metadata.json").read_bytes()).hexdigest()
        == selection["baseline_metadata_sha256"]
    )
    models = {"current": YoloDetector(baseline), "fine_tuned": YoloDetector(candidate)}
    plan = {
        **{
            k: selection[k]
            for k in [
                "manifest_sha256",
                "candidate_metadata_sha256",
                "baseline_metadata_sha256",
                "validation_gain",
            ]
        },
        "versions": {k: v.version for k, v in models.items()},
        "freshness": "AOI uses never-used adaptation groups excluding all prior fit/validation/test groups; VisA PCB3/4 normal images are disjoint from development PCB1/2; neither was scored before selection",
        "limits": "Same-source AOI holdout with unknown physical board identity; external VisA normal-image FPR is not target-camera clean-board FPR. Five defect classes only.",
    }
    Path("docs/next-batch-comparison.plan.json").write_text(json.dumps(plan, indent=2))
    report = {**plan, "results": {}}
    for name, model in models.items():
        rows = predict_rows(model, manifest["splits"]["test"], f"Fresh AOI {name}")
        clean = predict_rows(model, manifest["clean"]["test"], f"Fresh external clean {name}")
        metrics = measured(rows, model.class_thresholds)
        normal = clean_metrics(
            [
                {**r, "predictions": filter_predictions(r["predictions"], model.class_thresholds)}
                for r in clean
            ]
        )
        report["results"][name] = {
            "metrics": metrics,
            "external_clean": normal,
            "average_precision": average_precision([r for r in rows if r["kind"] == "full"], classes=5),
            "per_class": {
                str(c): measured(
                    [
                        {
                            **r,
                            "truth": [g for g in r["truth"] if g["class_id"] == c],
                            "predictions": [p for p in r["predictions"] if p["class_id"] == c],
                        }
                        for r in rows
                    ],
                    model.class_thresholds,
                )
                for c in range(5)
            },
        }
        Path(f"artifacts/next_batch/fresh-{name}.json").write_text(json.dumps(rows))
        Path(f"artifacts/next_batch/fresh-clean-{name}.json").write_text(json.dumps(clean))
        print(json.dumps({"model": name, **metrics, "external_clean": normal}), flush=True)
    old, new = [report["results"][k]["metrics"] for k in ["current", "fine_tuned"]]
    oldclean, newclean = [report["results"][k]["external_clean"] for k in ["current", "fine_tuned"]]
    report["acceptance_passed"] = (
        selection["validation_gain"]
        and new["tp"] > old["tp"]
        and all(new[k] <= old[k] for k in ["fp", "fp_flagged_full_images", "roi_proxy_flags"])
        and newclean["flagged_images"] <= oldclean["flagged_images"]
    )
    report["changes"] = {
        "recall_pp": 100 * (new["recall"] - old["recall"]),
        "fp_boxes": new["fp"] - old["fp"],
        "fp_images": new["fp_flagged_full_images"] - old["fp_flagged_full_images"],
        "proxy_flags": new["roi_proxy_flags"] - old["roi_proxy_flags"],
        "external_clean_flags": newclean["flagged_images"] - oldclean["flagged_images"],
    }
    output.write_text(json.dumps(report, indent=2))
    print(
        json.dumps({"acceptance_passed": report["acceptance_passed"], "changes": report["changes"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
