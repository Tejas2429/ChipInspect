"""Measured verifier experiment, including the rejected earlier candidate."""

import json
from pathlib import Path

from core.calibration import filter_predictions
from core.evaluation import match


def main():
    report = json.loads(Path("docs/aoi-verifier-v3-comparison.json").read_text())
    selection = json.loads(Path("docs/aoi-verifier-v3-selection.json").read_text())
    manifest = json.loads(Path("data/aoi_verifier_v3/manifest.json").read_text())
    verifier = json.loads(Path("artifacts/models/aoi_verifier_v3/verifier.json").read_text())
    lines = [
        "# AOI recall and false-alarm improvement: crop verifier",
        "",
        "Free local CPU training, validation and fresh evaluation. Same YOLO checkpoint weights as the current AOI model, with a new AOI-trained ExtraTrees patch verifier and validation-frozen class thresholds. No paid APIs, GPU service or cloud resources.",
        "",
        "The earlier higher-resolution/class-threshold candidate was rejected: on its separate 512-image fresh holdout, recall rose from 32.58% to 35.78% but false boxes rose from 31 to 48 and FP-flagged images from 25 to 43. That candidate was never installed. Its failure informed this next experiment; those tested groups are excluded from the new final set and were not used to fit or calibrate the verifier. See `aoi-recall-v2-comparison.md`.",
        "",
        f"Verifier: {verifier['training_images']} original AOI training images, {verifier['training_samples']} crops ({verifier['positive_crops']} positive / {verifier['negative_crops']} negative), 160 ExtraTrees, max depth 20, seed 42. Positive examples use training GT boxes/jitter and class-correct proposals at IoU>=0.5. Hard negatives use low-overlap/wrong-class training proposals and annotation-free training ROIs. Ambiguous proposal IoU 0.25..0.5 is excluded. Ground-truth/proposal context features are the project's 592-dimensional NumPy HOG, grayscale appearance, class and geometry features. No validation or test crops are used for fitting. Training loader explicitly chunks four images before prediction, and joins results to source records by resolved path.",
        "",
        manifest["protocol"],
        "",
        f"New fresh final set: **{manifest['test_full_images']} full AOI images**, with annotation-free crop proxies, excluding training, validation and all three previously evaluated test rounds. Source near-duplicate groups are partitioned together, but physical board identity is unknown. Source: author [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329) and [paper](https://www.nature.com/articles/s41597-024-03656-8). This remains a same-collection holdout, not a new factory acquisition.",
        "",
        f"Frozen selected size: **{selection['selected']['imgsz']}**; thresholds (open/short/mousebite/spur/spurious_copper/pin_hole): **{selection['selected']['thresholds']}**. Validation FP box/image budget factor: **{selection['selected']['factor']}** relative to baseline; proxy flags must be zero. All selection used the extended 1,024-image validation set and its 412 crop proxies. Score rule: sqrt(YOLO score * verifier probability), an uncalibrated ranking score.",
        "",
        "| Paired fresh test | Recall | Precision | TP / FP / FN | Images with false boxes | Crop proxy flags | AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["results"].items():
        m = item["metrics"]
        lines.append(
            f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['tp']} / {m['fp']} / {m['fn']} | {m['fp_flagged_full_images']} / {m['images']} | {m['roi_proxy_flags']} / {m['roi_proxy_images']} | {item['average_precision']['map50']:.2%} |"
        )
    lines.extend(["", "Additional image-level checks (shared-class-positive images only):"])
    for name, folder in [("current_aoi", "aoi_before_recall_v2"), ("candidate", "aoi_verifier_v3")]:
        rows = json.loads(Path(f"artifacts/aoi_verifier_v3/fresh-{name}.json").read_text())
        thresholds = json.loads(Path(f"artifacts/models/{folder}/metadata.json").read_text())[
            "class_thresholds"
        ]
        positive = [r for r in rows if r["kind"] == "full" and r["truth"]]
        covered = sum(
            match(filter_predictions(r["predictions"], thresholds), r["truth"])["tp"] > 0 for r in positive
        )
        unflagged = sum(not filter_predictions(r["predictions"], thresholds) for r in positive)
        lines.append(
            f"- {name}: at least one correctly matched defect on {covered}/{len(positive)} images; no predictions on {unflagged}/{len(positive)}. Any-prediction flags can include false boxes, so that latter counter is not true-positive image recall."
        )
    lines.extend(
        [
            "",
            f"No-increase acceptance passed: **{report['acceptance_passed']}**. Recall change **{report['changes']['recall_pp']:+.2f} percentage points**; false boxes **{report['changes']['fp_boxes']:+d}**; false-flagged images **{report['changes']['fp_flagged_full_images']:+d}**; crop flags **{report['changes']['roi_proxy_flags']:+d}**. Deployment is allowed only if fresh TP strictly increases and all three false-alarm counts do not increase. A failure preserves the installed model, without tuning on this final set.",
            "",
            "**This is finite-sample evidence, not a guarantee on future production. No verified full-board clean-image FPR is available.** False boxes on defective full images and alarm rate on annotation-free crops are distinct measures. Crop proxies exclude all nine source annotations plus a 12px margin but depend on annotation completeness. Unsupported-only images are never called clean. Five shared classes only; pin_hole and four other native source types are unsupported. AOI outcomes always require human review. Research-data/model licensing limitations remain; source data and artifacts are not redistributed.",
            "",
            "Metrics: class-aware box matches at IoU 0.5. An FP-flagged image has at least one unmatched/wrong-class predicted box. AP is the project's ranked 101-point evaluator at a common 0.05 proposal floor, with IoU 0.50:0.05:0.95. Do not directly compare earlier 36.49% recall from a different test set. Both methods in this table receive the same single image, without a clean reference at inference.",
            "",
            "Audit: `aoi-verifier-v3-protocol.json`, `aoi-verifier-v3-selection.json`, `aoi-verifier-v3-comparison.plan.json`, `aoi-verifier-v3-comparison.json`; prediction caches under ignored `artifacts/aoi_verifier_v3`; frozen baseline under `artifacts/models/aoi_before_recall_v2`; candidate under `artifacts/models/aoi_verifier_v3`. Model and manifest hashes are frozen before final inference. The baseline bundle remains available for rollback.",
            "",
            "Reproduction after initial data preparation: `python -m scripts.train_aoi_verifier`; `python -m scripts.select_aoi_verifier`; `python -m scripts.compare_aoi_recall --verifier-v3`; `python -m scripts.report_aoi_verifier`. Validation proposal caches from the preceding fixed size experiment are required. Frozen outputs cannot be overwritten; reproductions are not newly untouched tests. Publish only through `python -m scripts.publish_aoi_recall --verifier-v3`, which checks fresh gates and frozen hashes, installs verifier files and atomically replaces metadata. Restart API after installation.",
        ]
    )
    Path("docs/aoi-verifier-v3-comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
