"""Install a recovered bundle only after the frozen validation and fresh gates pass."""

import argparse
import json
import shutil
from pathlib import Path

from core.inference import YoloDetector
from scripts.recover_aoi import digest, read, write_new


def main(
    report_path="docs/aoi-recovery-comparison.json",
    selection_path="docs/aoi-recovery-selection.json",
    candidate_path="artifacts/models/aoi_recovery",
    output_path="docs/aoi-recovery-installation.json",
):
    report = read(report_path)
    selection = read(selection_path)
    if not report["accepted"] or not selection["validation_gain"]:
        raise ValueError("Recovery failed validation or fresh false-alarm gates; keep current model")
    assert report["selection_sha256"] == digest(selection_path)
    root = Path.cwd().resolve()
    current = (root / "artifacts/models/aoi").resolve()
    candidate = (root / candidate_path).resolve()
    previous = (root / "artifacts/models/aoi_before_recovery").resolve()
    staged = (root / "artifacts/models/aoi_recovery_install_stage").resolve()
    # Every directory move stays within the explicitly checked workspace.
    for path in [current, candidate, previous, staged]:
        if not path.is_relative_to(root / "artifacts/models"):
            raise ValueError("Bundle path escapes the intended workspace")
    assert digest(current / "metadata.json") == report["current"]["metadata_sha256"]
    assert digest(candidate / "metadata.json") == report["recovered"]["metadata_sha256"]
    if previous.exists() or staged.exists():
        raise RuntimeError("An installation or backup already exists; inspect before continuing")
    shutil.copytree(candidate, staged)
    model = YoloDetector(staged)
    assert model.version == report["recovered"]["model_version"]
    current.rename(previous)
    try:
        staged.rename(current)
        installed = YoloDetector(current)
        assert installed.version == model.version
    except Exception:
        if current.exists():
            current.rename(staged)
        previous.rename(current)
        raise
    result = {
        "model_version": installed.version,
        "metadata_sha256": digest(current / "metadata.json"),
        "previous_metadata_sha256": digest(previous / "metadata.json"),
        "comparison_sha256": digest(report_path),
        "previous_bundle": str(previous),
        "serving_restart_required": True,
    }
    write_new(output_path, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", default="docs/aoi-recovery-comparison.json")
    parser.add_argument("--selection", default="docs/aoi-recovery-selection.json")
    parser.add_argument("--candidate", default="artifacts/models/aoi_recovery")
    parser.add_argument("--output", default="docs/aoi-recovery-installation.json")
    args = parser.parse_args()
    main(args.comparison, args.selection, args.candidate, args.output)
