# Checkpoint rejection diagnosis and localization-aware repair

The repaired model qualified on validation and was tested once on the reserved 440 AOI images. Recall increased, but false boxes and false-affected image counts increased. **The final acceptance rule failed; the current installed model is unchanged. No test-set tuning or second candidate evaluation was performed.**

## Why no earlier checkpoint passed

1. The previous selector required both greater recall and 20% fewer false boxes/affected images. This is stricter than the requested no-increase contract. At equal validation budgets, the final epoch already qualified: 413 TP / 43 FP versus the installed 409 TP / 46 FP. The new workflow prefers a 20% or 10% margin when possible, but permits the exact no-increase budget. It never permits extra validation false boxes/images, proxy flags or clean-image alarms. Original experiment results remain intact.

2. The frozen verifier was trained on the earlier detector's proposal distribution and excluded class-aware IoU .25-.5 near misses. At the final epoch's equal-budget point, 19 of 43 validation false boxes were localization near misses. The old minimum 24-pixel context crop can encode different tiny boxes identically even when their mutual IoU is below .5; a new regression test demonstrates this exact case.

## Repair and validation protocol

A fixed final-epoch YOLO checkpoint was retained. New ExtraTrees verifiers were fitted on full-replay TRAIN images only: 6,144 images, 44,895 crops, including 13,048 localization-negative crops. Correct-class IoU >= .5 proposals and GT/jitters are positive; incorrectly located proposals and shifted GT boxes are negative, including the near misses previously ignored. No validation/final labels were used for fitting.

A 592-feature context-only control isolates training changes. The 1,180-feature v2 verifier adds the proposed box's own grayscale appearance, gradients and actual box geometry. Old model bundles remain supported. Frozen original, quality-v1 and quality-v2 verifiers were compared at fixed detector weights .25/.5/.75, using validation only. All model, manifest and cache hashes were checked. Three actual validation predictions matched the selected cache before freezing.

Four hundred already-evaluated author-normal VisA images were explicitly reassigned to development stress testing; their former test status is retired. Both flagged-image and false-box counts were bounded against the current model; the original 100 PCB1/2 normals also had to retain zero flags. The separate 100 reserved normals were excluded. No normal-development images were used for classifier fitting.

The chosen quality-v2/.25 model qualified with a 10% validation FP-image margin:

| Same validation data | Current | Selected repair |
|---|---:|---:|
| Detected GT boxes | 409 | 419 |
| Recall | 36.71% | 37.61% |
| False boxes | 46 | 40 |
| FP-affected images | 40 | 36 |
| Known normal-image flags | 4/400 | 1/400 |
| ROI-proxy flags | 0/412 | 0/412 |

## Reserved final comparison

Exactly the same 440 untouched source images, containing 536 shared-class GT boxes, 202 ROI proxies and 100 reserved author-normal VisA images were evaluated for both models. Settings were frozen before inference.

| Metric | Current | Selected repair |
|---|---:|---:|
| Detected GT boxes | 203 | 226 |
| Recall | 37.87% | 42.16% |
| Precision | 89.04% | 88.98% |
| False boxes | 25 | 28 |
| FP-affected images | 19 | 25 |
| ROI-proxy flags | 0 | 0 |
| Reserved normal-image flags | 0/100 | 0/100 |

Recall rose by 4.29 percentage points (+23 detections), but false boxes increased by 3 and FP-affected images by 6. Hence no promotion. Zero observed normal flags in 100 images still has a Wilson 95% upper bound of 3.70%; this is an external domain and does not establish target-camera normal-board FPR.

Post-test diagnostic analysis, without any model or threshold changes: localization-near-miss false boxes fell from 14 to 12, while background/unsupported-pattern false boxes rose from 8 to 12 and wrong-class false boxes from 3 to 4. The localization repair helped its targeted error type but did not eliminate the overall generalization tradeoff. Validation qualification is not a guarantee of unchanged false alarms on unseen images.

The 440-image cohort is now consumed for acceptance evaluation. It must not be presented as fresh for further model selection; subsequent reuse is diagnostic/development only. A new independent final dataset is required for the next acceptance experiment. Physical-board identity remains unknown, and this is a group-disjoint subset of the same AOI collection, not another factory. Five shared classes and mandatory review remain unchanged.

## Verification and reproducibility

- Windows: 111 tests passed. Linux source-only checkout: 99 passed, 12 skipped missing local data/models. Ruff and Docker build passed.
- Actual staged v2 inference matched Windows/Linux outputs on three validation examples. This does not imply that the rejected candidate was deployed.
- The unchanged current model passed live API uploads, batching, exports, history/review, malformed upload handling, metrics and UI integration checks.
- Canonical metadata and weights match the frozen baseline. No failed model was installed. Data, feature matrices, weights and logs remain local and ignored by Git. No paid compute or API was used.

Commands for this frozen experiment are `python -m scripts.repair_replay train`, `select`, and `test`; they refuse overwrites. Existing experiment artifacts are required. References: [budget diagnosis](replay-repair-budget-diagnosis.json), [localization diagnosis](replay-repair-localization-diagnosis.json), [training protocol](replay-repair-protocol.json), [retired-test development amendment](replay-repair-clean-amendment.json), [frozen selection](replay-repair-selection.json), [final comparison](replay-repair-comparison.json), [post-test diagnostics](replay-repair-post-test-error-analysis.json), [current live checks](replay-repair-current-live.json).
