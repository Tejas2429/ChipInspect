"""Document implemented workflow changes and the controlled fine-tuning outcome."""

import json
from pathlib import Path


def main():
    report = json.loads(Path("docs/next-batch-comparison.json").read_text())
    selection = json.loads(Path("docs/next-batch-selection.json").read_text())
    normal = json.loads(Path("data/external/visa_clean/manifest.json").read_text())
    lines = [
        "# Next batch: loaders, reviewed labels, clean evaluation and fine-tuning",
        "",
        "Implemented locally using free resources. The controlled fine-tune failed validation/fresh acceptance and is retained as an experiment; the previously accepted AOI model stays installed. Application improvements are independent of that model decision.",
        "",
        "## Loader fixes",
        "",
        "`scripts/calibrate.py` and `scripts/cache_predictions.py` now use `core.batched_prediction.bounded_predictions`, default batch 4 with an explicit `--batch` argument. Tests exercise both actual CLI entry points with a predictor that rejects oversized input lists and verify the 2/2/1 chunk pattern. Source-result paths drive label lookup. These fixes do not rerun or overwrite any old model cache.",
        "",
        "## Review and label export",
        "",
        "- Local canvas: draw boxes, select/move, relabel and remove. Native-coordinate boxes are clamped to image dimensions; server validation rejects invalid/nonfinite/out-of-bounds boxes. A JSON fallback remains available. Initial predictions are suggestions requiring explicit human approval.",
        "- SQLite review events append rather than replace history. A legacy latest review is migrated once as a clearly marked snapshot, without inventing older history. Database triggers reject event update/delete; the latest review remains available to old API clients. This is application/SQLite immutability, not protection against a database administrator changing the schema.",
        "- Reviewer, UTC time, visual clean/defective/unknown status, completeness, optional board/layout and capture-session IDs are captured. Names are self-reported; local prototype authentication is unchanged.",
        "- `/inspections/{id}/reviews` exposes revisions. `/labels/export` emits complete reviewed COCO labels; `include_images=true` adds PNGs in a ZIP with matching paths and hashes. The latest complete explicit review is required; uncertain/incomplete/unknown reviews are excluded. Empty corrections alone are never converted to clean labels. A later incomplete review removes export eligibility without erasing prior events.",
        "- The review taxonomy supports the six scan types plus the four additional native AOI types, with explicit version `pcb-review-union10-v1`. This does not expand the deployed detector, which still supports five AOI classes. Class-agnostic difference/anomaly labels are excluded from semantic training exports.",
        "- Snapshot export joins the latest review event in one SQL statement and records the review event ID, source hash, model and taxonomy. Limit/offset are supported; metadata/image packages have a 64 MiB cap. Corrected labels do not trigger automatic retraining.",
        "- A consistent SQLite backup was created before the live migration at ignored `artifacts/backups/before-review-events.sqlite3`. The actual browser draw/move/remove/save check is recorded in `batch-canvas-verification.json`; its incomplete test labels were verified absent from training export.",
        "",
        "Usage: History -> Export complete reviewed labels. A reviewed package can be evaluated with `python -m scripts.evaluate_clean_boards --reviewed-coco PATH/annotations.coco.json --image-root PATH --output REPORT.json`. Only explicit complete visually clean human labels are used, with safe image-root resolution and exported-image hash checks.",
        "",
        "## Source-labeled normal PCB evaluation",
        "",
        "Source: [VisA author project](https://github.com/amazon-science/spot-diff), [AWS public dataset registry](https://registry.opendata.aws/visa/). Zou et al., SPot-the-Difference, ECCV 2022. Dataset license CC BY 4.0. No AWS account or paid resource was created.",
        "",
        f"Downloaded {sum(len(v) for v in normal['splits'].values())} original author-normal PCB images using checksum-validated tar headers and ETag-pinned bounded HTTP ranges ({normal['downloaded_bytes'] / 1024**2:.1f} MiB in the completed fetch), rather than the whole archive. Every selected path is cross-checked against the author's normal-label CSV. The source ETag, offsets, label CSV hash and per-image hashes are in `data/external/visa_clean/manifest.json`.",
        "",
        "Development: 50 PCB1 + 50 PCB2 normal images. Sealed final: 50 PCB3 + 50 PCB4 normal images, so PCB layout categories do not overlap development. No VisA images were used to train weights or the verifier. These are author-labeled visually normal PCB images in a different acquisition domain; they are not electrical certification or clean boards from the DsPCBSD target camera. Clean-only evaluation cannot establish defect sensitivity on VisA: a model flagging nothing would obtain zero false alarms.",
        "",
        "`core.clean_evaluation` rejects ROI proxies, missing normal provenance, nonempty ground truth and implicit empty-label negatives. Reports include image flag rate, false-box count and image-level binomial Wilson 95% intervals. Correlation among captures may reduce effective sample size, so these bounds are not board-level generalization guarantees. `scripts.evaluate_clean_boards` supports the external manifest and human-reviewed clean COCO packages.",
        "",
        "## Controlled fine-tune and selection",
        "",
        "Snapshot baseline: `artifacts/models/aoi_next_batch_baseline`. Initialized from its YOLO checkpoint, retaining the original accepted bundle unchanged. Fixed two CPU epochs at 416, batch 8, four threads, first five modules frozen, AdamW lr0=0.00015 and warmup=0.5. Training: 1,024 class-balanced small-defect positives from the original training set, 1,024 never-used adaptation images and 512 original training ROI negatives. The additional backbone layers were unfrozen relative to the previous freeze=10 run. Training manifests, arguments and result hashes are recorded.",
        "",
        "Checkpoint selection uses the old 512 full validation images plus 202 proxies. Operating-point selection uses the extended 1,024 full images plus 412 proxies and 100 normal VisA development images. Fixed variants: no verifier or the frozen AOI verifier. Class thresholds are searched under 80%, then 100% baseline FP-box/image budgets, zero AOI proxy flags and no increase in normal-development flags. The candidate failed validation recall improvement; a pre-test reporting policy freezes the best feasible candidate anyway for the requested one-shot comparison and forbids its publication when validation fails.",
        "",
        f"Frozen variant: {selection['selected']['variant']}; thresholds {selection['selected']['thresholds']}. Validation gain: {selection['validation_gain']}. The fine-tuned verifier variant reuses the training-only forest without refitting on any new test data. See `next-batch-selection.json` for all trials.",
        "",
        "Fresh AOI test: 512 previously unused adaptation-partition images, excluding every earlier fitting/validation/test group, plus 197 newly derived annotation-free proxies. These are same-collection held-out images; physical board IDs are not known. Evaluation allocation, candidate and baseline hashes were frozen before final inference. VisA final PCB3/4 images were likewise never scored before selection froze.",
        "",
        "| Same fresh AOI inputs | Box recall | Precision | TP / FP / FN | Images with false boxes | ROI proxy flags | AP50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["results"].items():
        m = item["metrics"]
        lines.append(
            f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['tp']} / {m['fp']} / {m['fn']} | {m['fp_flagged_full_images']} | {m['roi_proxy_flags']} / {m['roi_proxy_images']} | {item['average_precision']['map50']:.2%} |"
        )
    lines.extend(
        [
            "",
            "| External author-normal PCB images | Flagged images | Observed flag rate | Wilson 95% interval |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, item in report["results"].items():
        m = item["external_clean"]
        low, high = m["wilson_95_interval"]
        lines.append(
            f"| {name} | {m['flagged_images']} / {m['images']} | {m['false_alarm_rate']:.2%} | {low:.2%}–{high:.2%} |"
        )
    lines.extend(
        [
            "",
            f"Acceptance passed: **{report['acceptance_passed']}**. AOI recall change {report['changes']['recall_pp']:+.2f} percentage points, false boxes {report['changes']['fp_boxes']:+d}, images with false boxes {report['changes']['fp_images']:+d}, external normal flags {report['changes']['external_clean_flags']:+d}. The current accepted model is retained. A better clean-only flag rate does not compensate for lower AOI sensitivity and higher false boxes. No final-test tuning or repeat evaluation was used to rescue this candidate.",
            "",
            "Metrics use class-aware IoU 0.5. AP uses the project 101-point evaluator at the 0.05 proposal floor. Earlier 38.50% recall was measured on another holdout; compare only the paired rows here. The target-camera clean-board FPR remains unknown; the separate author-normal external benchmark is now measured.",
            "",
            "## Verification and artifacts",
            "",
            "Automated coverage includes actual legacy loader entry points, append-only history/migration, contradictory clean-label rejection, complete-label eligibility, latest-event snapshot export, COCO coordinates/native classes, ZIP image hashes, human clean-package evaluation, clean/proxy separation, external-clean union budgets and fresh-group disjointness. Current test/live evidence is recorded separately in `batch-implementation-verification.json` after deployment checks.",
            "",
            "Primary artifacts: `docs/next-batch-protocol.json`, `next-batch-selection.json`, `next-batch-comparison.plan.json`, `next-batch-comparison.json`, `batch-canvas-verification.json`. Rejected model: ignored `artifacts/models/aoi_next_batch`. Training: `runs/aoi_next_batch/results.csv`. Clean subset: ignored `data/external/visa_clean`. Data and model licensing restrictions remain; no public upload was performed.",
            "",
            "Reproduction: prepare initial datasets, then `scripts.prepare_next_batch`; train using the recorded fixed arguments; `scripts.fetch_clean_pcbs`; `scripts.select_next_batch`; `scripts.compare_next_batch`; `scripts.report_next_batch`. Frozen outputs reject overwrite. Reproductions are not newly untouched holdouts. Review export and clean-image evaluation can be used independently of model experiments.",
        ]
    )
    Path("docs/NEXT_BATCH_RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
