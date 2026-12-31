# AOI recall improvement with fixed false-alarm constraints

Free local CPU experiment using the already trained eight-epoch AOI weights. No cloud, paid API or additional weight training. Validation selects inference resolution and five class-specific thresholds; unchanged checkpoint weights and both complete bundles are retained.

Data: original author [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329), [paper](https://www.nature.com/articles/s41597-024-03656-8). The original source archive and overlap audit are documented in `external-protocol.json`. Existing research-data and model licensing limitations remain; data and weights are not published.

Validation: 1024 photographs and 412 annotation-free ROI proxies. It combines the old validation split with 512 additional diagnostic-partition photographs, excluding training groups. Fresh test: 512 photographs and 200 proxies, with groups excluded from both previous external test rounds, validation and training. Exact input hashes and group disjointness are checked. Physical-board IDs remain unknown. This is a same-collection fresh holdout, not another factory acquisition.

Validation only: deterministic beam search over five class thresholds at each inference size. Maximize TP subject to FP-box count, full-image FP-flag count and ROI proxy-flag count budgets. First try 80% of baseline FP boxes and 85% of baseline FP images, with zero ROI flags; if no recall gain use exact baseline FP/image budgets with zero ROI flags. Select highest validation TP, then fewer false boxes, fewer flagged images, then smaller input size. No weight training or final-test tuning.

The deterministic search keeps a bounded set of candidate threshold states; it finds a feasible solution but does not prove global optimality. Image flags are unions across classes, not sums that double-count images. A full-image FP flag means at least one unmatched/wrong-class predicted box at class-aware IoU 0.5; it is not a clean-board rejection rate.

Frozen selected input size: **416**; class thresholds in open/short/mousebite/spur/spurious_copper/pin_hole order: **[0.4, 0.675, 0.375, 0.35, 0.5, 1.0]**. Buffered validation budget tier: **True**. Candidate and manifest hashes were saved before any new test inference.

| Same fresh inputs | Recall | Precision | TP / FP / FN | Full images with FP | Crop-proxy flags | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| current_aoi | 32.58% | 84.80% | 173 / 31 / 358 | 25 / 512 | 0 / 200 | 61.80% |
| candidate | 35.78% | 79.83% | 190 / 48 / 341 | 43 / 512 | 0 / 200 | 62.61% |

Fresh acceptance passed: **False**. Recall change: **+3.20 percentage points**; FP boxes: **+17**; FP-flagged full images: **+18**; crop flags: **+0**.

Deployment gate: strictly higher TP/recall on the same fresh inputs, with no increase in each of FP-box count, FP-flagged full-image count and ROI proxy-flag count. A failed test rejects deployment and does not trigger tuning on that test. No-increase is an observed result on this finite holdout, not a statistical guarantee on future production inputs.

**No verified full-board clean-image false-alarm rate is available.** The crop negatives exclude all nine source annotations plus a 12px margin, but depend on annotation completeness and are only proxies. Unsupported-only full images remain `is_clean=false`. The task covers five shared defect classes; four source types and pin_hole remain unsupported. AOI results always require review, regardless of whether this experiment passes.

Metrics use class-aware IoU 0.5 operating matches; AP uses the project's confidence-ranked 101-point evaluator with proposal floor 0.05 and IoU 0.50:0.05:0.95. Per-class results, hashes and frozen versions are in `aoi-recall-v2-comparison.json` and `.plan.json`. Raw validation/test predictions remain in ignored `artifacts/aoi_recall_v2`. Original bundle: `artifacts/models/aoi_before_recall_v2`; frozen candidate: `artifacts/models/aoi_recall_v2`. The previous 36.49% recall was measured on a different holdout and must not be directly compared with this table.

Reproduction: `python -m scripts.prepare_aoi_recall`; `python -m scripts.select_aoi_recall`; `python -m scripts.compare_aoi_recall`; `python -m scripts.report_aoi_recall`. Frozen manifests/results are protected against overwrite. A reproduction is not another untouched test. Inference at a larger selected resolution costs additional CPU time, if selected; no controlled latency improvement is claimed.
