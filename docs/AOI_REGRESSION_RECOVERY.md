# AOI regression investigation and recovery results

Neither recovery met the full acceptance rule. The original accepted AOI bundle remains installed, byte-identical in metadata and weights to the frozen baseline. No failed candidate was published. All work used local CPU, existing open-source software and freely accessible author data; no paid compute or inference APIs.

## Why the fine-tune regressed

The measured regression is primarily in high-precision confidence ranking, rather than raw proposal coverage: on the same extended validation set, correct-class IoU >= .5 proposal coverage changed from 822/1,114 GT boxes to 821/1,114. Mean best correct-proposal detector score fell from 0.4113 to 0.3383. At the accepted false-alarm budget, the failed fine-tune detected 326 defects versus the accepted pipeline's 409. These scores are not calibrated probabilities.

The training recipe replayed only 1,024 of the original 4,096 full images, added 1,024 new full images and kept 512 ROI negatives. It selected old positives by small defect size and class balance, changing mean GT box area from 451 to 355 pixels squared. It also unfroze more backbone layers and ran only two epochs. These are observed distribution/schedule changes, not individually proven causal effects.

A concrete configuration defect was confirmed: explicit AdamW used bias warmup LR 0.1 despite lr0 0.00015, a 666.7x starting ratio. scripts/train.py now caps the default AdamW bias warmup at min(0.1, lr0), exposes an explicit override, and rejects invalid learning rates. A matched two-epoch rerun changed only this rate, besides run/output names. Trainer validation AP50 rose from 57.45% to 58.40%, but extended-validation constrained TP improved only from 326 to 334. Thus this bug contributes but does not fully explain or repair the regression.

All 3,274 fine-tune training/validation images matched source hashes and native dimensions; all 4,479 labels matched class mapping and reconstructed original coordinates within 2.85e-14 pixels. No loader/label conversion corruption was found. Resetting normalization buffers worsened validation performance. Weight averaging, a refreshed training-only verifier and fixed score-fusion variants were evaluated only on validation; checkpoint AP improvements did not reliably improve recall under the required false-alarm constraints.

## Two sequential fresh comparisons

Each round froze a candidate before inference and compared it with the same accepted model. The second round was initiated after the first failed; BOTH rounds are disclosed. No fitting or threshold selection used either final cohort. Values across rounds must not be treated as a shared benchmark.

| Fresh cohort | Model | Recall | True detections | False boxes | FP-affected images | External normal flags |
|---|---|---:|---:|---:|---:|---:|
| 492 unused adaptation images + 199 ROI proxies + 100 new VisA normals | current | 34.85% | 215 | 26 | 23 | 1/100 |
| 492 unused adaptation images + 199 ROI proxies + 100 new VisA normals | recovered | 38.74% | 239 | 34 | 31 | 0/100 |
| 512 unused diagnostic-role images + 206 ROI proxies + another 100 VisA normals | current | 28.72% | 164 | 28 | 27 | 1/100 |
| 512 unused diagnostic-role images + 206 ROI proxies + another 100 VisA normals | recovered | 28.72% | 164 | 28 | 27 | 1/100 |

The first selected candidate kept accepted YOLO weights, refreshed the crop verifier using 6,144 training-only images / 32,057 crops and selected detector/verifier fusion weight .25. It raised recall by 3.89 percentage points but added eight false boxes and eight affected images, so it was rejected.

The second candidate kept accepted YOLO weights, the original verifier and all class thresholds. It boosted only open/mousebite proposals with verifier score >= .95 using .25/.75 fusion, while retaining original selected detections. Four validation detections were added with zero extra validation false alarms; actual inference matched all four cached rescue examples. On the second fresh cohort it added no detections and no false alarms, so it was rejected for lack of recall gain.

ROI flags stayed zero for both models in both rounds. Each fresh clean cohort had 100 unique author-normal VisA images, excluding all previously used normal IDs and hashes. A 1/100 observed clean flag rate has Wilson 95% interval 0.18%–5.45%; zero/100 has upper bound 3.70%. These are external assembled-PCB images, not target-camera normal AOI boards. AOI images are fresh group-disjoint subsets of the same DsPCBSD+ collection; physical-board identity and cross-factory generalization are not established. The second round explicitly reallocates never-used diagnostic-role groups before inference.

## Implementation and verification

82 automated tests pass; Ruff passes. Tests cover safe warmup, recovery operations, full training replay, both fresh-group allocations, normal-image exclusions, score weighting and monotonic boost behavior, and refusal to install failed experiments. Cached scoring was checked against actual model inference. Model bundle promotion is guarded by validation gain and fresh TP/FP/image/ROI/clean checks, with a workspace-contained backup and rollback. No promotion was attempted because both candidates failed.

Evidence: [diagnosis](aoi-regression-diagnosis.json), [first selection](aoi-recovery-selection.json), [first fresh comparison](aoi-recovery-comparison.json), [second selection](aoi-conservative-selection.json), [second fresh comparison](aoi-conservative-comparison.json). Source normal data: [VisA author repository](https://github.com/amazon-science/spot-diff), CC BY 4.0. Source AOI provenance remains in THIRD_PARTY_NOTICES.md; research restrictions are unchanged.

Reproducible local stages are scripts.recover_aoi (prepare/variants/trained/select/test), scripts.refresh_aoi_verifier, scripts.aoi_recovery_fusion, scripts.diagnose_aoi_regression and scripts.conservative_aoi_recovery (prepare/test). Frozen experiment outputs refuse overwriting. Training/data/model artifacts stay local and ignored by Git. Further recall improvement without additional false alarms remains unachieved; the installed model still requires human review and supports only the five shared classes.
