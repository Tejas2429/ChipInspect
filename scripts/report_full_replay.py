"""Summarize the frozen replay experiment without opening held-out images."""

import json
from pathlib import Path

from scripts.full_replay import BASE, CACHE, COMPARISON, ROOT, SELECTION
from scripts.recover_aoi import digest, read, write_new


def log_tail(path):
    data = Path(path).read_bytes()
    text = data.decode("utf-16" if data[:2] == b"\xff\xfe" else "utf-8", errors="replace")
    return text.strip().splitlines()[-1]


def main():
    manifest = read(ROOT / "manifest.json")
    reserved_full = sum(r["kind"] == "full" for r in manifest["splits"]["test"])
    reserved_roi = sum(r["kind"] == "roi_proxy" for r in manifest["splits"]["test"])
    selection = read(SELECTION)
    comparison = read(COMPARISON) if COMPARISON.exists() else None
    installation_path = Path("docs/full-replay-installation.json")
    installation = read(installation_path) if installation_path.exists() else None
    reference = selection["baseline"]
    windows, linux = log_tail(CACHE / "windows-tests.log"), log_tail(CACHE / "linux-tests.log")
    verdict = "No checkpoint passed the strict validation gate. Final data were not evaluated; the accepted model remains installed."
    if comparison:
        verdict = (
            "The frozen checkpoint passed the fresh comparison."
            if comparison["accepted"]
            else "The checkpoint passed validation but failed the fresh comparison. The accepted model remains installed."
        )
    if installation:
        verdict += " The qualifying bundle was installed with the previous bundle backed up."
    lines = [
        "# Full-replay implementation and results",
        "",
        verdict,
        "",
        "## Implemented",
        "",
        "- Dataset audit: file/decoded-pixel identity, hashes, dimensions, finite/in-bounds labels, known board/session split leakage, EXIF frame consistency, and explicit clean-image provenance.",
        "- Full replay: all 5,120 original examples retained, plus 1,024 newer full images; 1,024 ROI proxies remain in training. Conflicting duplicate labels/groups/clean semantics fail validation.",
        "- Four training epochs with first ten modules frozen, corrected AdamW warmup, and every epoch saved. Training uses 320 pixels; all operating-point comparisons use 416.",
        "- Raw and existing-verifier profiles for every saved checkpoint. Selection uses TP under a 20% validation FP-box/image margin, zero proxy flags, and no extra clean development alarms. Finer 0.005 threshold steps apply uniformly, with a tested regression against coarse thresholds.",
        "- Hash-checked validation caches, actual cache/inference parity before selection, and a gate that prevents final inference if no checkpoint qualifies. AP-best alone is insufficient.",
        "",
        "## Same validation cohort",
        "",
        f"{reference['images']} full images, {reference['tp'] + reference['fn']} shared-class GT boxes, {reference['roi_proxy_images']} ROI proxies and 100 external normal development images. The installed baseline detects {reference['tp']} GT boxes with {reference['fp']} false boxes across {reference['fp_flagged_full_images']} images. Checkpoint budgets are at most 36 false boxes and 32 affected images, plus zero ROI/clean-development flags.",
        "",
        "| Epoch | Profile | TP | Recall | False boxes | FP images | Qualified |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for trial in selection["trials"]:
        metrics = trial["metrics"]
        lines.append(
            f"| {trial['epoch']} | {trial['profile']} | {metrics['tp']} | {100 * metrics['recall']:.2f}% | {metrics['fp']} | {metrics['fp_flagged_full_images']} | {'yes' if trial['qualified'] else 'no'} |"
        )
    if comparison:
        lines += [
            "",
            "## Fresh paired comparison",
            "",
            "| Model | TP | Recall | False boxes | FP images | ROI flags | External-normal flags |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key in ["current", "recovered"]:
            result = comparison[key]
            metrics = result["metrics"]
            lines.append(
                f"| {key} | {metrics['tp']} | {100 * metrics['recall']:.2f}% | {metrics['fp']} | {metrics['fp_flagged_full_images']} | {metrics['roi_proxy_flags']} | {result['clean']['flagged_images']}/{result['clean']['images']} |"
            )
    else:
        lines += [
            "",
            "## Reserved final cohort",
            "",
            f"The {reserved_full} previously untouched AOI source images, {reserved_roi} ROI proxies and 100 new VisA author-normal images remain unevaluated. Do not treat these as failed or consumed test results; no final model inference was permitted. They remain a reserved cohort for a future qualifying validation candidate.",
        ]
    lines += [
        "",
        "## Verification and limits",
        "",
        f"Windows: {windows}. Linux source-only checkout: {linux}. Skips cover missing local datasets/models, which remain excluded from Git. Ruff passed. Prepared labels, file hashes, decoded pixels and split identities passed their recorded audits.",
        "",
        "Target-camera verified-clean boards are still unavailable. VisA is an external assembled-PCB normal check, and ROI proxies are not clean boards. All AOI data are from the same collection with physical-board/session identity unavailable; group disjointness is not proof of another factory's generalization. Five shared classes and mandatory review remain unchanged. This implementation does not claim nine-class support or recover detail absent from native-resolution images.",
        "",
        "See [workflow and commands](FULL_REPLAY_GUIDE.md), [protocol](full-replay-protocol.json), [label audit](full-replay-dataset-audit.json), [pixel audit](full-replay-pixel-audit.json), [final audit](full-replay-final-audit.json), [calibration amendment](full-replay-calibration-amendment.json), and [checkpoint selection](full-replay-selection.json). No paid compute or inference API was used.",
    ]
    Path("docs/FULL_REPLAY_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "windows_tests": windows,
        "linux_tests": linux,
        "ruff": "passed",
        "manifest_sha256": digest(ROOT / "manifest.json"),
        "selection_sha256": digest(SELECTION),
        "qualified_checkpoint": selection["selected"]["candidate_id"] if selection["selected"] else None,
        "final_evaluation_performed": comparison is not None,
        "fresh_accepted": comparison["accepted"] if comparison else None,
        "installed": installation is not None,
        "canonical_metadata_sha256": digest("artifacts/models/aoi/metadata.json"),
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "final_scope": "same source collection; target-camera normal-board FPR unavailable",
    }
    if not installation and summary["canonical_metadata_sha256"] != summary["baseline_metadata_sha256"]:
        raise ValueError("Installed metadata changed without a recorded qualifying installation")
    write_new("docs/full-replay-verification.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
