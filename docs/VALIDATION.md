# Validation and measured results

These are executed local checks, not target metrics. The model benchmark is a research PCB-scan benchmark, not factory validation.

## Next batch implementation and controlled fine-tuning

- Remaining legacy prediction loaders now explicitly chunk inputs; tests exercise both CLI entry points. Visual canvas drawing/moving/removal and saving were tested in the actual browser, including native-coordinate updates and exclusion of the incomplete automated test review from training exports. Duplicate class options after component rerenders were corrected.
- Review events are append-only with one-time legacy snapshots; latest complete human labels export as COCO JSON or hash-checked PNG ZIP. Contradictory clean labels, uncertain/incomplete eligibility, event immutability, snapshot/event identity, ZIP coordinates/paths/hashes and reviewed-clean evaluation are tested. Optional board/session IDs are retained. Existing predictions remain separate.
- Source-labeled external clean evaluation: VisA author-normal images, CC BY 4.0; 100 PCB1/2 development and 100 PCB3/4 final. No VisA images trained weights/verifier. Current model flagged 2/100 final normal images; candidate 0/100. Wilson 95% image-level intervals are reported. This does not measure target-camera or electrical-clean performance.
- Controlled two-epoch CPU fine-tune: 2,560 training images/crops, more backbone layers unfrozen, fixed AdamW schedule. It failed validation and the untouched paired 512-image test: current/candidate recall 39.62%/31.63%, false boxes 19/31, false-flagged images 19/30, proxy flags 0/197 each. The candidate was rejected and the accepted AOI bundle retained byte-for-byte. [Full batch result](NEXT_BATCH_RESULTS.md).
- Windows 74 passed; Linux Docker 66 passed / 8 skipped for unavailable local model/data assets. Ruff passed. The VisA manifest is checked against author normal labels, image hashes and disjoint development/final layout categories. Live current AOI API/UI checks: `batch-aoi-live.json`; original-model regression: `batch-original-model-smoke.json`; actual canvas evidence: `batch-canvas-verification.json`. Operational deployment/restart and current-model identity evidence: `batch-implementation-verification.json`.

## Accepted AOI recall verifier

- The first resolution/class-threshold candidate failed the fresh gate (false boxes 31 -> 48) and was rejected without replacing the baseline. Its report is `aoi-recall-v2-comparison.md`.
- A new ExtraTrees verifier was fitted on 26,947 original AOI training-only examples. Validation selected 416-pixel inference and class thresholds under half the baseline FP-box/image budgets, with zero crop-proxy flags. No previous test data was used for fitting or calibration.
- A separate untouched 485-image holdout excluded training, validation and every previous test group. On identical inputs, box recall 34.95% -> 38.50%, precision 82.74% -> 92.38%, false boxes 39 -> 17, images with false boxes 34 -> 16, proxy flags 0/200 -> 0/200. Correctly localized shared defects appeared on 150/288 -> 157/288 positive images. All three no-increase gates passed. [Full protocol and comparison](aoi-verifier-v3-comparison.md).
- Windows: 60 passed. Linux Docker: 54 passed, 6 skipped because local datasets/model artifacts are not mounted. Ruff checks passed. The suite includes an explicit bounded-loader regression after correcting an image-list path that could otherwise load an unbounded batch; prediction results are also joined to source records by resolved path.
- Actual deployed AOI uploads, batching, history, images, review, exports, malformed input, score-rule/verifier-score persistence, metrics and UI rendering passed: `aoi-verifier-v3-live-verification.json`. Verifier/model reload and inspection/image/review persistence are recorded in `aoi-verifier-v3-deployment.json`; original scan-model regression in `aoi-verifier-v3-original-model-smoke.json`. Prometheus/Grafana were rechecked.
- No verified clean-board FPR is available. No-increase is empirical on this finite same-collection holdout, not a future production guarantee. Only five classes are supported; all outcomes require review. The original AOI baseline bundle is retained for rollback.

## AOI training baseline and deployment

- Trained YOLO11n for eight local CPU epochs on 4,096 real AOI photographs and 1,024 annotation-free crop negatives. Validation: 512 photographs plus 202 proxies. Original DeepPCB model preserved as `yolo`; new model is the separate `aoi` mode.
- Validation froze threshold 0.4 before the new test was opened. The 512 fresh photographs/groups exclude the previously inspected external-test groups. On these same images, recall increased from 0.53% to 36.49%, precision from 2.97% to 83.87%, and false boxes fell from 98 to 40 (59% fewer). The fixed binarized baseline reached 8.42% recall with 190 false boxes. [Full comparison](aoi-training-comparison.md).
- Negative crop proxies: AOI 0/203 flagged, raw baseline 1/203, binarized baseline 22/203. These are annotation-free crops, not verified clean boards; full-board clean-image FPR remains unmeasured. This is a fresh held-out split of the same source collection, not an independent factory acquisition.
- Final automated checks: Windows 54 passed; Linux Docker 50 passed, 4 skipped because local datasets/models are not mounted. Ruff checks passed. Actual source/crop provenance, split group/hash disjointness, disabled pin_hole outputs, threshold constraints, unavailable-model errors and mandatory AOI review are covered.
- Rebuilt and started the actual Docker stack. Three positive validation uploads, a two-image batch, history/image retrieval, review, filtered exports, malformed-input rejection and AOI metrics passed. Streamlit AppTest rendered actual deployed AOI results through Inspect/History/System. Evidence: `aoi-live-verification.json`.
- The original model passed its live regression smoke after adding AOI: `aoi-original-model-smoke.json`. Prometheus scraping and Grafana provisioning were checked again in `stack-verification.json`. API restart, AOI readiness and saved inspection/image/review persistence are recorded in `aoi-restart-verification.json`.
- AOI model version: `yolo-pcb-df7f61d4fbe3-pd6c47c75`. Only five shared classes are supported; four native source types and pin_hole are out of scope. Every AOI outcome remains `review_required`; 36.49% recall is inadequate for automatic factory acceptance.

## Earlier external verification follow-up

- Fresh DsPCBSD+ final comparison: 512 images after a separate 256-image diagnostic set; five shared classes, no detected prior image overlap. Raw previous/improved recall: 1.15% / 1.54%, showing failed domain transfer. [Full report](external-comparison.md).
- New regression suite: 48 Windows tests passed. Linux container: 45 passed, 3 skipped because local datasets/model artifacts are not mounted; one configuration warning for the model marker because the test configuration was not mounted.
- Six live color/grayscale external diagnostic uploads returned and persisted `review_required`. All 1,000 old benchmark inputs produced zero new domain-check warnings. Evidence: `external-safety.json`.
- The rebuilt running Docker API passed actual-model inspection, history, image, review, export, malformed-input, three-request concurrency and metrics checks: `external-live-smoke.json`. Prometheus scrape and Grafana provisioning were rechecked: `stack-verification.json`.
- Model weights and operating thresholds are unchanged. External preprocessing remains experimental and is not installed. Source collection has no verified clean boards; no external clean-image false-alarm result is claimed. Application checks passing do not resolve the model's transfer failure.

## Application

- Windows automated tests: 42 collected; 0 failures, 0 errors, 0 skips.
- Real live-model smoke: 10 validation scans, 51 predicted regions.
- Linux Docker tests: 41 executed, 0 failures/errors; trained-model case excluded from this subset and exercised separately on Windows and through the live Docker API.
- Clean live examples: 10 of 10 templates without predicted defect regions (small software smoke sample, not the quality benchmark).
- Concurrent API requests: 3 successful at concurrency 3.
- Annotated-image retrieval, review, exports, malformed upload and metrics: passed.
- HTTP end-to-end p50 / p95: 199.5 / 396.2 ms (small validation sample).
- Docker monitoring: API readiness True; Prometheus scrape up True; Grafana dashboard provisioned True.
- Docker restart preserved the saved inspection and PNG: True.

The test suite includes controlled fixtures for request correctness, a real temporary API for UI tests, actual dataset conversion, anomaly save/load checks, and the installed trained PCB model. Synthetic fixtures do not count as model-quality evidence.

## PCB development benchmark

Evaluation split: test, 500 defective scans plus 500 clean templates. Confidence threshold selected on validation: 0.7.

Previously inspected development benchmark; candidate selected using validation only. No independent generalization claim.
Paired comparison with the previous deployed model: `recall-comparison.md` and `recall-comparison.json`.

| Metric | Measured |
|---|---:|
| mAP@0.5 | 0.8297 |
| mAP@0.5:0.95 | 0.5377 |
| Clean-template false-reject proxy | 0.0240 |
| Defective-image no-detection escape rate | 0.0060 |
| Operating precision at IoU 0.5 | 0.9215 |
| Operating recall at IoU 0.5 | 0.6538 |
| Operating f1 at IoU 0.5 | 0.7649 |
| Operating f2 at IoU 0.5 | 0.6941 |

AP protocol: 101-point interpolated AP, confidence-ranked greedy box matching, IoU 0.50:0.05:0.95, shared detector proposal floor 0.05, max 300 proposals/image; not the previous Ultralytics evaluator
Class thresholds and optional verifier settings are recorded in model metadata. The scalar confidence field is the minimum class score threshold.

| Class | Precision | Recall | Missed boxes | False boxes |
|---|---:|---:|---:|---:|
| open | 0.9738 | 0.5645 | 287 | 10 |
| short | 0.8316 | 0.3410 | 315 | 33 |
| mousebite | 0.9446 | 0.6109 | 228 | 21 |
| spur | 0.9278 | 0.6915 | 149 | 26 |
| spurious_copper | 0.9604 | 0.9397 | 28 | 18 |
| pin_hole | 0.8534 | 0.8298 | 80 | 67 |

Paired current/candidate overlays where outcomes differ: `artifacts/recall-comparison`. Full per-image outcomes and source hashes: `recall-comparison.json`.

## Class-agnostic localization comparison

Reference comparison receives an aligned clean template. YOLO receives one image. These are not equal-input systems; this table compares localization only.

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| reference_localization | 0.0027 | 0.0446 | 0.0052 |

Reference baseline rejected 18 image pairs. Their ground-truth boxes count as unlocalized false negatives; these samples were not dropped. Rejections require review and are reported separately from no-detection escapes.

## CPU inference timing

Model-only timings exclude upload, decoding, annotation and storage. They are device/load-specific.

| Method | p50 ms | p95 ms | Samples |
|---|---:|---:|---:|
| yolo | 99.1 | 137.0 | 1000 |
| reference | 7.4 | 10.3 | 500 |

## Experimental anomaly mode

Method: ResNet18 layer2 random patch bank; 500 held-out defective/normal pairs.

- Image AUROC: 0.5049.
- Defective-image recall at normal-validation threshold: 0.0280.
- Clean-template false-reject proxy: 0.0280.
- Sampled pixel AUROC using paired-difference proxy masks: 0.7337.

This is a normal-PCB feature-bank experiment, not MVTec performance or full PatchCore. Read its limitations before using the threshold for decisions.

## Limitations

- The initial detector's test false alarms informed the addition of normal training examples. Final results are a previously inspected development benchmark, not a new independent holdout; a fresh external dataset is required to establish generalization. The original report is preserved in benchmark_initial.json.
- The anomaly experiment failed to meaningfully discriminate defective from normal PCB images. It is exposed only as an experimental heatmap; its API outcomes always require manual review.
- Source folder is not guaranteed board identity. Official test shares source folders with trainval. Near-duplicate/crop leakage cannot be excluded. No real production clean-board set.
- Clean templates are curated proxies, not a production clean-board set.
- Reference baseline receives an aligned reference; YOLO receives one image.
- Reference identical-image false-alarm proxy is trivial and should not imply real robustness.
- Rejected reference comparisons count as unlocalized ground-truth boxes (false negatives), not excluded samples; rejection rate is separate from no-detection escape rate.
- Inference timing excludes upload, image decode, annotation and storage.
- Reference baseline results are retained from the prior unchanged-dataset run; they are not part of the new paired timing comparison.
- Patch verifier is fitted on training crops and hard negatives only. Both deployed methods use a single image at inference.
- Only the stated laptop/native and Docker paths were checked. Colab cells were syntax-checked locally; a hosted GPU session was not run.
- MVTec/transistor data, industrial cameras, real conveyors, actual production data, cloud deployment and ground-truth monitoring are not validated.
- Metrics are not acceptance criteria for an industrial deployment. No detected defect is not a product-quality certificate.

Machine-readable evidence: `benchmark.json`, `anomaly-benchmark.json`, `live-smoke.json`, `stack-verification.json`, and `test-results.xml` in this folder.
