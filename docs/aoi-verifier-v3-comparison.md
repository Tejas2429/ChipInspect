# AOI recall and false-alarm improvement: crop verifier

Free local CPU training, validation and fresh evaluation. Same YOLO checkpoint weights as the current AOI model, with a new AOI-trained ExtraTrees patch verifier and validation-frozen class thresholds. No paid APIs, GPU service or cloud resources.

The earlier higher-resolution/class-threshold candidate was rejected: on its separate 512-image fresh holdout, recall rose from 32.58% to 35.78% but false boxes rose from 31 to 48 and FP-flagged images from 25 to 43. That candidate was never installed. Its failure informed this next experiment; those tested groups are excluded from the new final set and were not used to fit or calibrate the verifier. See `aoi-recall-v2-comparison.md`.

Verifier: 5120 original AOI training images, 26947 crops (17584 positive / 9363 negative), 160 ExtraTrees, max depth 20, seed 42. Positive examples use training GT boxes/jitter and class-correct proposals at IoU>=0.5. Hard negatives use low-overlap/wrong-class training proposals and annotation-free training ROIs. Ambiguous proposal IoU 0.25..0.5 is excluded. Ground-truth/proposal context features are the project's 592-dimensional NumPy HOG, grayscale appearance, class and geometry features. No validation or test crops are used for fitting. Training loader explicitly chunks four images before prediction, and joins results to source records by resolved path.

After rejected resolution-only v2, fit one 160-tree ExtraTrees verifier on original AOI train-only GT/jitter, proposals and ROI negatives. Select 320 or 416 input with class thresholds on the same extended validation set; require greater TP at <=50% baseline FP boxes and FP-image counts, zero proxy flags; if no gain, try <=65%, then <=80%. No weight training or use of any previous test for fitting/calibration. Open remaining untouched groups once; require greater fresh TP and no increase in FP boxes, FP images or ROI flags. Reject if any fresh gate fails.

New fresh final set: **485 full AOI images**, with annotation-free crop proxies, excluding training, validation and all three previously evaluated test rounds. Source near-duplicate groups are partitioned together, but physical board identity is unknown. Source: author [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329) and [paper](https://www.nature.com/articles/s41597-024-03656-8). This remains a same-collection holdout, not a new factory acquisition.

Frozen selected size: **416**; thresholds (open/short/mousebite/spur/spurious_copper/pin_hole): **[0.65, 0.725, 0.5, 0.55, 0.575, 1.0]**. Validation FP box/image budget factor: **0.5** relative to baseline; proxy flags must be zero. All selection used the extended 1,024-image validation set and its 412 crop proxies. Score rule: sqrt(YOLO score * verifier probability), an uncalibrated ranking score.

| Paired fresh test | Recall | Precision | TP / FP / FN | Images with false boxes | Crop proxy flags | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| current_aoi | 34.95% | 82.74% | 187 / 39 / 348 | 34 / 485 | 0 / 200 | 62.21% |
| candidate | 38.50% | 92.38% | 206 / 17 / 329 | 16 / 485 | 0 / 200 | 68.22% |

Additional image-level checks (shared-class-positive images only):
- current_aoi: at least one correctly matched defect on 150/288 images; no predictions on 122/288. Any-prediction flags can include false boxes, so that latter counter is not true-positive image recall.
- candidate: at least one correctly matched defect on 157/288 images; no predictions on 123/288. Any-prediction flags can include false boxes, so that latter counter is not true-positive image recall.

No-increase acceptance passed: **True**. Recall change **+3.55 percentage points**; false boxes **-22**; false-flagged images **-18**; crop flags **+0**. Deployment is allowed only if fresh TP strictly increases and all three false-alarm counts do not increase. A failure preserves the installed model, without tuning on this final set.

**This is finite-sample evidence, not a guarantee on future production. No verified full-board clean-image FPR is available.** False boxes on defective full images and alarm rate on annotation-free crops are distinct measures. Crop proxies exclude all nine source annotations plus a 12px margin but depend on annotation completeness. Unsupported-only images are never called clean. Five shared classes only; pin_hole and four other native source types are unsupported. AOI outcomes always require human review. Research-data/model licensing limitations remain; source data and artifacts are not redistributed.

Metrics: class-aware box matches at IoU 0.5. An FP-flagged image has at least one unmatched/wrong-class predicted box. AP is the project's ranked 101-point evaluator at a common 0.05 proposal floor, with IoU 0.50:0.05:0.95. Do not directly compare earlier 36.49% recall from a different test set. Both methods in this table receive the same single image, without a clean reference at inference.

Audit: `aoi-verifier-v3-protocol.json`, `aoi-verifier-v3-selection.json`, `aoi-verifier-v3-comparison.plan.json`, `aoi-verifier-v3-comparison.json`; prediction caches under ignored `artifacts/aoi_verifier_v3`; frozen baseline under `artifacts/models/aoi_before_recall_v2`; candidate under `artifacts/models/aoi_verifier_v3`. Model and manifest hashes are frozen before final inference. The baseline bundle remains available for rollback.

Reproduction after initial data preparation: `python -m scripts.train_aoi_verifier`; `python -m scripts.select_aoi_verifier`; `python -m scripts.compare_aoi_recall --verifier-v3`; `python -m scripts.report_aoi_verifier`. Validation proposal caches from the preceding fixed size experiment are required. Frozen outputs cannot be overwritten; reproductions are not newly untouched tests. Publish only through `python -m scripts.publish_aoi_recall --verifier-v3`, which checks fresh gates and frozen hashes, installs verifier files and atomically replaces metadata. Restart API after installation.
