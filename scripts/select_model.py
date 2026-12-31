"""Choose between calibrated candidates using validation records only."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/pcb"))
    args = parser.parse_args()
    candidates = []
    for directory in args.candidates:
        metadata = json.loads((directory / "metadata.json").read_text())
        if hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("Candidate checksum does not match calibration")
        metrics = (
            metadata.get("operating_metrics")
            or metadata["validation_sweep"][str(metadata["confidence_threshold"])]
        )
        candidates.append(
            {
                "directory": str(directory),
                "threshold": metadata["confidence_threshold"],
                "normal_target_met": metadata.get("normal_false_reject_target_met", False),
                "validation": metrics,
                "sha256": metadata["sha256"],
            }
        )
    best = max(candidates, key=lambda row: (row["normal_target_met"], row["validation"]["f2"]))
    source = Path(best["directory"])
    if source.resolve() == args.output.resolve():
        raise ValueError("Candidate and installed output directories must be separate")
    args.output.mkdir(parents=True, exist_ok=True)
    selected_metadata = json.loads((source / "metadata.json").read_text())
    filenames = ["best.pt", "metadata.json"] + (
        ["verifier.joblib", "verifier.json"] if selected_metadata.get("verifier") else []
    )
    for filename in filenames:
        shutil.copy2(source / filename, args.output / filename)
    report = {
        "policy": "Prefer normal-validation target met, then maximum validation F2. No test metric used for candidate selection.",
        "selected": best,
        "candidates": candidates,
        "benchmark_status": "Initial test false alarms informed the normal-inclusive follow-up; subsequent test results are an inspected benchmark.",
    }
    Path("docs/model-selection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
