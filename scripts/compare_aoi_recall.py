"""One-shot paired fresh comparison of frozen AOI recall candidate and baseline."""

import argparse
import hashlib
import json
from pathlib import Path

from core.aoi_calibration import measured
from core.average_precision import average_precision
from core.images import decode_image
from core.inference import YoloDetector


def acceptable(baseline, candidate):
    return candidate["tp"] > baseline["tp"] and all(
        candidate[key] <= baseline[key] for key in ["fp", "fp_flagged_full_images", "roi_proxy_flags"]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier-v3", action="store_true")
    args = parser.parse_args()
    stem = "aoi-verifier-v3" if args.verifier_v3 else "aoi-recall-v2"
    directory = "aoi_verifier_v3" if args.verifier_v3 else "aoi_recall_v2"
    output = Path(f"docs/{stem}-comparison.json")
    if output.exists():
        raise RuntimeError("Fresh comparison cannot be overwritten")
    selection = json.loads(Path(f"docs/{stem}-selection.json").read_text())
    manifest_path = Path(f"data/{directory}/manifest.json")
    candidate = Path(f"artifacts/models/{directory}")
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == selection["manifest_sha256"]
    assert (
        hashlib.sha256((candidate / "metadata.json").read_bytes()).hexdigest()
        == selection["candidate_metadata_sha256"]
    )
    manifest = json.loads(manifest_path.read_text())
    baseline = Path("artifacts/models/aoi_before_recall_v2")
    assert (
        hashlib.sha256((baseline / "metadata.json").read_bytes()).hexdigest()
        == manifest["baseline_metadata_sha256"]
    )
    models = {"current_aoi": YoloDetector(baseline), "candidate": YoloDetector(candidate)}
    plan = {
        "versions": {key: model.version for key, model in models.items()},
        "manifest_sha256": selection["manifest_sha256"],
        "candidate_metadata_sha256": selection["candidate_metadata_sha256"],
        "baseline_metadata_sha256": manifest["baseline_metadata_sha256"],
        "fresh_acceptance": manifest.get(
            "fresh_acceptance", "Strictly higher fresh TP; no increase in FP boxes, FP images or ROI flags"
        ),
        "limits": manifest["limits"],
    }
    Path(f"docs/{stem}-comparison.plan.json").write_text(json.dumps(plan, indent=2))
    report = {**plan, "results": {}}
    paired_inputs = []
    for name, model in models.items():
        rows = []
        for index, record in enumerate(manifest["splits"]["test"]):
            data = Path(record["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == record["sha256"]
            rows.append({**record, "predictions": model.predict(decode_image(data), raw=True)})
            if index % 128 == 0:
                print(f"Fresh {name}: {index}/{len(manifest['splits']['test'])}", flush=True)
        full = [r for r in rows if r["kind"] == "full"]
        result = measured(rows, model.class_thresholds)
        report["results"][name] = {
            "metrics": result,
            "average_precision": average_precision(full, classes=5),
            "per_class": {
                str(label): measured(
                    [
                        {
                            **r,
                            "truth": [g for g in r["truth"] if g["class_id"] == label],
                            "predictions": [p for p in r["predictions"] if p["class_id"] == label],
                        }
                        for r in rows
                    ],
                    model.class_thresholds,
                )
                for label in range(5)
            },
        }
        Path(f"artifacts/{directory}/fresh-{name}.json").write_text(json.dumps(rows))
        paired_inputs.append([(r["id"], r["sha256"]) for r in rows])
        print(json.dumps({"pipeline": name, **result}), flush=True)
    assert paired_inputs[0] == paired_inputs[1]
    old, new = [report["results"][key]["metrics"] for key in ["current_aoi", "candidate"]]
    report["acceptance_passed"] = acceptable(old, new)
    report["changes"] = {
        "recall_pp": 100 * (new["recall"] - old["recall"]),
        "fp_boxes": new["fp"] - old["fp"],
        "fp_flagged_full_images": new["fp_flagged_full_images"] - old["fp_flagged_full_images"],
        "roi_proxy_flags": new["roi_proxy_flags"] - old["roi_proxy_flags"],
    }
    output.write_text(json.dumps(report, indent=2))
    print(
        json.dumps({"acceptance_passed": report["acceptance_passed"], "changes": report["changes"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
