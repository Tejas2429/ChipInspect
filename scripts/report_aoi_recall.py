"""Publish AOI recall improvement and its exact no-increase acceptance outcome."""

import json
from pathlib import Path


def main():
    result = json.loads(Path("docs/aoi-recall-v2-comparison.json").read_text())
    selected = json.loads(Path("docs/aoi-recall-v2-selection.json").read_text())
    protocol = json.loads(Path("docs/aoi-recall-v2-protocol.json").read_text())
    lines = [
        "# AOI recall improvement with fixed false-alarm constraints",
        "",
        "Free local CPU experiment using the already trained eight-epoch AOI weights. No cloud, paid API or additional weight training. Validation selects inference resolution and five class-specific thresholds; unchanged checkpoint weights and both complete bundles are retained.",
        "",
        "Data: original author [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329), [paper](https://www.nature.com/articles/s41597-024-03656-8). The original source archive and overlap audit are documented in `external-protocol.json`. Existing research-data and model licensing limitations remain; data and weights are not published.",
        "",
        f"Validation: {protocol['counts']['val']['full']} photographs and {protocol['counts']['val']['roi_proxy']} annotation-free ROI proxies. It combines the old validation split with 512 additional diagnostic-partition photographs, excluding training groups. Fresh test: {protocol['counts']['test']['full']} photographs and {protocol['counts']['test']['roi_proxy']} proxies, with groups excluded from both previous external test rounds, validation and training. Exact input hashes and group disjointness are checked. Physical-board IDs remain unknown. This is a same-collection fresh holdout, not another factory acquisition.",
        "",
        protocol["selection"],
        "",
        "The deterministic search keeps a bounded set of candidate threshold states; it finds a feasible solution but does not prove global optimality. Image flags are unions across classes, not sums that double-count images. A full-image FP flag means at least one unmatched/wrong-class predicted box at class-aware IoU 0.5; it is not a clean-board rejection rate.",
        "",
        f"Frozen selected input size: **{selected['selected']['imgsz']}**; class thresholds in open/short/mousebite/spur/spurious_copper/pin_hole order: **{selected['selected']['thresholds']}**. Buffered validation budget tier: **{selected['selected']['buffered']}**. Candidate and manifest hashes were saved before any new test inference.",
        "",
        "| Same fresh inputs | Recall | Precision | TP / FP / FN | Full images with FP | Crop-proxy flags | AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["results"].items():
        m = item["metrics"]
        lines.append(
            f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['tp']} / {m['fp']} / {m['fn']} | {m['fp_flagged_full_images']} / {m['images']} | {m['roi_proxy_flags']} / {m['roi_proxy_images']} | {item['average_precision']['map50']:.2%} |"
        )
    lines.extend(
        [
            "",
            f"Fresh acceptance passed: **{result['acceptance_passed']}**. Recall change: **{result['changes']['recall_pp']:+.2f} percentage points**; FP boxes: **{result['changes']['fp_boxes']:+d}**; FP-flagged full images: **{result['changes']['fp_flagged_full_images']:+d}**; crop flags: **{result['changes']['roi_proxy_flags']:+d}**.",
            "",
            "Deployment gate: strictly higher TP/recall on the same fresh inputs, with no increase in each of FP-box count, FP-flagged full-image count and ROI proxy-flag count. A failed test rejects deployment and does not trigger tuning on that test. No-increase is an observed result on this finite holdout, not a statistical guarantee on future production inputs.",
            "",
            "**No verified full-board clean-image false-alarm rate is available.** The crop negatives exclude all nine source annotations plus a 12px margin, but depend on annotation completeness and are only proxies. Unsupported-only full images remain `is_clean=false`. The task covers five shared defect classes; four source types and pin_hole remain unsupported. AOI results always require review, regardless of whether this experiment passes.",
            "",
            "Metrics use class-aware IoU 0.5 operating matches; AP uses the project's confidence-ranked 101-point evaluator with proposal floor 0.05 and IoU 0.50:0.05:0.95. Per-class results, hashes and frozen versions are in `aoi-recall-v2-comparison.json` and `.plan.json`. Raw validation/test predictions remain in ignored `artifacts/aoi_recall_v2`. Original bundle: `artifacts/models/aoi_before_recall_v2`; frozen candidate: `artifacts/models/aoi_recall_v2`. The previous 36.49% recall was measured on a different holdout and must not be directly compared with this table.",
            "",
            "Reproduction: `python -m scripts.prepare_aoi_recall`; `python -m scripts.select_aoi_recall`; `python -m scripts.compare_aoi_recall`; `python -m scripts.report_aoi_recall`. Frozen manifests/results are protected against overwrite. A reproduction is not another untouched test. Inference at a larger selected resolution costs additional CPU time, if selected; no controlled latency improvement is claimed.",
        ]
    )
    Path("docs/aoi-recall-v2-comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
