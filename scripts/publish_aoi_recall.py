"""Install frozen recall metadata only if every paired fresh gate passes."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.compare_aoi_recall import acceptable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier-v3", action="store_true")
    args = parser.parse_args()
    stem = "aoi-verifier-v3" if args.verifier_v3 else "aoi-recall-v2"
    directory = "aoi_verifier_v3" if args.verifier_v3 else "aoi_recall_v2"
    report_path = Path(f"docs/{stem}-comparison.json")
    report = json.loads(report_path.read_text())
    old, new = [report["results"][key]["metrics"] for key in ["current_aoi", "candidate"]]
    if not report["acceptance_passed"] or not acceptable(old, new):
        raise RuntimeError("Fresh acceptance failed: installed AOI model is preserved")
    candidate = Path(f"artifacts/models/{directory}")
    current = Path("artifacts/models/aoi")
    assert (
        hashlib.sha256((candidate / "metadata.json").read_bytes()).hexdigest()
        == report["candidate_metadata_sha256"]
    )
    assert (
        hashlib.sha256((current / "metadata.json").read_bytes()).hexdigest()
        == report["baseline_metadata_sha256"]
    )
    assert (candidate / "best.pt").read_bytes() == (current / "best.pt").read_bytes(), (
        "This experiment must not change weights"
    )
    metadata = json.loads((candidate / "metadata.json").read_text())
    if metadata.get("verifier"):
        expected = metadata["verifier"]["sha256"]
        assert hashlib.sha256((candidate / "verifier.joblib").read_bytes()).hexdigest() == expected
        for filename in ["verifier.joblib", "verifier.json"]:
            temporary_verifier = current / (filename + ".tmp")
            temporary_verifier.write_bytes((candidate / filename).read_bytes())
            temporary_verifier.replace(current / filename)
    # Atomic metadata replacement; the service reloads on explicit restart.
    temporary = current / "metadata.recall-v2.tmp"
    temporary.write_bytes((candidate / "metadata.json").read_bytes())
    temporary.replace(current / "metadata.json")
    Path(f"docs/{stem}-deployment.json").write_text(
        json.dumps(
            {
                "fresh_acceptance_passed": True,
                "comparison_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                "baseline_version": report["versions"]["current_aoi"],
                "candidate_version": report["versions"]["candidate"],
                "installed_metadata_sha256": report["candidate_metadata_sha256"],
                "service_restart_required": True,
            },
            indent=2,
        )
    )
    print("Fresh no-increase gates passed; frozen AOI metadata installed. Restart API to load it.")


if __name__ == "__main__":
    main()
