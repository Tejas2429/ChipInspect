"""Promote the validation-frozen candidate only after the requested regression checks pass."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comparison", type=Path, default=Path("docs/recall-comparison.json"))
    a = p.parse_args()
    report = json.loads(a.comparison.read_text())
    selection = json.loads(Path("docs/recall-experiment-selection.json").read_text())
    source = Path(selection["selected"]["directory"]).resolve()
    root = Path(__file__).resolve().parents[1]
    if not source.is_relative_to(root / "artifacts/models"):
        raise ValueError("Candidate must be in this workspace's model directory")
    old, new = (report["models"][name] for name in ["current", "candidate"])
    if not (
        new["operating_metrics"]["recall"] > old["operating_metrics"]["recall"]
        and new["operating_metrics"]["normal_false_reject_rate"]
        < old["operating_metrics"]["normal_false_reject_rate"]
    ):
        raise ValueError(
            "Candidate did not improve both requested benchmark measures; current model retained"
        )
    metadata = json.loads((source / "metadata.json").read_text())
    for field in ["sha256", "imgsz", "class_thresholds", "verifier"]:
        if metadata.get(field) != new["metadata"].get(field):
            raise ValueError("Candidate changed since the comparison")
    destination = root / "artifacts/models/pcb"
    for name in ["best.pt", "metadata.json", "verifier.joblib", "verifier.json"]:
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    previous = json.loads(Path("docs/benchmark_before_recall.json").read_text())
    metric = new["operating_metrics"]
    previous.update(
        {
            "evaluation_status": report["status"],
            "model_metadata": metadata,
            "per_class": new["per_class"],
            "ap_method": new["average_precision"]["method"],
            "standard_detection_metrics": {
                "map50": new["average_precision"]["map50"],
                "map50_95": new["average_precision"]["map50_95"],
            },
        }
    )
    previous["operating_metrics"]["yolo_class_aware"] = metric
    # Class-agnostic localization is retained only for the unchanged reference baseline.
    previous["operating_metrics"].pop("yolo_localization", None)
    previous["clean_reference_false_reject_proxy"]["yolo"] = metric["normal_false_reject_rate"]
    previous["defective_image_escape_rate"]["yolo"] = metric["defective_image_escape_rate"]
    previous["timing"]["yolo"] = new["latency"]
    previous["timing_protocol"] = {
        "common_proposal_floor": 0.05,
        "warmup_per_model": 1,
        "excludes": ["decode", "annotation", "persistence", "HTTP"],
    }
    previous["failed_examples"] = [
        {"id": c["id"], **c["candidate"]}
        for c in report["cases"]
        if c["candidate"]["fn"] or c["candidate"]["fp"]
    ][:30]
    previous["limitations"] += [
        "Reference baseline results are retained from the prior unchanged-dataset run; they are not part of the new paired timing comparison.",
        "Patch verifier is fitted on training crops and hard negatives only. Both deployed methods use a single image at inference.",
    ]
    previous["comparison_report"] = str(a.comparison)
    Path("docs/benchmark.json").write_text(json.dumps(previous, indent=2))
    deployment = {
        **selection,
        "deployed": str(destination),
        "version": new["version"],
        "benchmark_acceptance": report["changes"],
        "independent_holdout": False,
    }
    Path("docs/model-selection.json").write_text(json.dumps(deployment, indent=2))
    print(json.dumps({"deployed": new["version"], "changes": report["changes"]}))


if __name__ == "__main__":
    main()
