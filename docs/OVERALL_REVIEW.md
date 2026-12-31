# ChipInspect overall review and next steps

Follow-up: the requested next batch implemented the remaining loader fixes, visual review/history/export, source-labeled clean evaluation and a controlled fine-tuning comparison. The fine-tune was rejected and the accepted model retained. See [NEXT_BATCH_RESULTS.md](NEXT_BATCH_RESULTS.md) for current implementation/evidence; findings below are the earlier review snapshot.

Review scope: inspected the current application, model bundles and saved evaluation predictions; reran Ruff and the 60-test Windows suite; brought up the existing Docker stack and reran actual AOI API/UI and monitoring checks. No model fitting, threshold changes or new model-quality experiment was performed. The diagnostic analysis below reuses the already evaluated 485-image holdout and must not be described as a fresh test.

## Overall assessment

The project is a working local research/portfolio prototype with reproducible model artifacts, bounded inference/training helpers, inspection persistence, human review and monitoring. Detection sensitivity and the missing clean-board/independent-acquisition evidence are the largest limitations. Software checks passing do not establish factory acceptance capability.

The current model detects five shared PCB defect classes. It is not a complete nine-class AOI inspector, wafer inspector or electrical test system. All AOI outcomes correctly require review. No paid resource was used for this review.

## Executed checks

- Ruff passed; Windows tests: 60 passed, no skips/failures. Prior Linux evidence was 54 passed / 6 data/model-dependent skips; this review did not rerun that container test suite.
- Docker was initially stopped; started the existing local stack without changing models or thresholds. API and UI became healthy. Real AOI uploads, batch, history, images, review, export, malformed-upload handling, verifier score-rule reporting and Streamlit Inspect/History/System rendering passed: `overall-check-live.json`.
- Prometheus scrape and Grafana health/dashboard provisioning passed again through `scripts.verify_stack`; current stack evidence is in `stack-verification.json`. Operational metrics are predictions and service health, not ground-truth manufacturing yield.
- Local Git checkout has no commits and no configured remote. A GitHub Actions workflow exists under `.github/workflows/tests.yml`, but there is no evidence here of a published repository or successful hosted CI run.
- No penetration test, dependency vulnerability audit, sustained load test, real camera/PLC integration or restore drill was performed. Existing prediction/review data was preserved.

## Model findings from the saved holdout

Current operating results: 206 TP, 17 FP and 329 FN across 535 shared-class ground-truth boxes on 485 photographs. Recall 38.50%, precision 92.38%. There are 16 images with false boxes and zero flags on 200 annotation-free crop proxies. Those proxies are not verified clean boards, so full-board clean-image false-alarm rate is still unknown.

| Class | TP | FP | FN | Recall |
|---|---:|---:|---:|---:|
| Open | 25 | 2 | 52 | 32.47% |
| Short | 13 | 1 | 24 | 35.14% |
| Mousebite | 48 | 5 | 77 | 38.40% |
| Spur | 82 | 6 | 136 | 37.61% |
| Spurious copper | 38 | 3 | 40 | 48.72% |

Spur and mousebite account for 213 of the 329 missed boxes; open and short have the lowest recall percentages. Prioritize both total missed-defect impact and class balance when collecting or reviewing examples.

Additional proposal diagnostics before operating thresholds:

- 368/535 boxes (68.8%) have area below 400 native pixels, i.e. below the area of a 20 x 20 square. This is an area bucket, not a claim that both dimensions are below 20 pixels.
- 414/535 labels have at least one class-correct proposal overlapping at IoU >=0.5. Therefore 121 have no such proposal at the stored 0.05 YOLO proposal floor. Proposal coverage is not achievable operating recall: it ignores one-to-one assignment and false alarms.
- Class-correct coverage at IoU >=0.3 is 457/535, indicating localization quality is another relevant diagnostic. Ignoring class gives IoU>=0.5 coverage on 439/535, indicating some class-confusion opportunity.
- Operating TP is only 206. Better detector/verifier discrimination and calibration deserve study alongside proposal generation; simply lowering thresholds would compromise the false-alarm constraint. The earlier higher-resolution-only candidate failed its fresh false-alarm gate.

## Priority 1: evidence and data

1. Acquire/curate genuinely clean AOI full images and human-verify their labels. Record acquisition, board/layout ID, imaging session and lighting/scale when available. Keep verified clean boards separate from annotation-free region proxies. No production FPR target can currently be validated.
2. Freeze a board/session-separated final test from a different acquisition where possible. Perceptual grouping is helpful but cannot substitute for physical board identity. Reserve this set before the next experiment; never recycle the currently inspected holdouts as newly untouched tests.
3. Add manual failure review for small defects, open/short confusion, spur and mousebite misses. Label hard negatives such as valid pads, track edges and unsupported native defects. Include realistic illumination, focus and imaging-scale variation; preserve original pixels rather than treating interpolation as new detail.
4. Report class-wise recall, false boxes/image, images with false boxes, verified-clean-board FPR when available, and paired uncertainty by board/session. Keep the three existing no-increase acceptance gates, but describe finite-sample outcomes rather than future guarantees.

## Priority 2: fix remaining bounded-loading paths

`scripts/calibrate.py` and `scripts/cache_predictions.py` still call Ultralytics prediction with an entire image-path list and `stream=True`. That is the same category of image-list loading hazard addressed in the verifier trainer: stream/batch flags do not by themselves establish bounded source loading. They should call `core.batched_prediction.bounded_predictions` and preserve result-to-path matching before the next large run.

This is a source-review finding; those legacy paths were not exercised on a large dataset during this review, to avoid repeating a known memory risk. The deployed single-image prediction path and latest verifier trainer do not use these whole-list calls. Add representative resource-boundary coverage for all remaining offline entry points.

## Priority 3: next model experiment

- Use the existing AOI checkpoint as initialization. Compare the frozen-backbone baseline against a controlled run that unfreezes more layers, with checkpointing and small batches. Evaluate class-balanced small-defect crop training and additional real training examples. Training more layers is a hypothesis to test, not a promised gain.
- Keep one experiment table with fixed configuration, training data hash, validation choice, model hash, false-alarm budgets and final acceptance. Select all sizes, thresholds and verifier variants on development data before opening the next final set.
- Retain the current accepted bundle as the baseline and rollback option. The new experiment must improve paired recall while meeting false-box, false-image and negative-proxy budgets; add verified clean-board constraints once suitable data exists.
- Colab can provide free accelerator access for interactive training, but resources, GPU availability and runtime duration are not guaranteed. Save checkpoints and make local CPU resumption possible. [Official Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Priority 4: make review feedback useful

The UI currently accepts corrected boxes as JSON, and `Store.review` overwrites the latest review. Add an image-based box editor, append-only review events with reviewer/time, and a curated COCO export. Link every correction to image hash, taxonomy version and model version. Keep human labels separate from predictions and require a reviewed export before retraining; do not automatically learn from every click.

This is a practical free improvement that supports later recall gains and gives a stronger end-to-end portfolio demonstration than another dashboard panel.

## Priority 5: complete the AOI taxonomy

The original dataset has nine native classes; the current AOI model covers five shared types. A native nine-class AOI model requires a new detection head/class map, converter, metadata validation, API/review schema and per-class tests. Do not map hole breakout to pin_hole. Keep the separate DeepPCB six-class mode explicit.

Treat this as a separate experiment with its own baseline and final set. Its scores will not be directly comparable with a five-class-only aggregate unless the shared-class subset is also reported.

## Priority 6: application reliability and packaging

- Add a bounded inference queue, request/concurrency/time limits and measurements of queue wait, detector time, verifier time and total latency. Locks serialize model prediction but do not establish a complete backpressure policy.
- Audit HTTP body limits independently of Content-Length and at the parser/proxy layer before network exposure. Current per-file and batch checks are useful but are not a complete streamed-body protection policy.
- Add SQLite-consistent backup plus image-artifact backup, a restore test, retention settings and disk-space monitoring. Persistent storage is implemented; a verified backup/restore system is not.
- Keep the current loopback-only deployment for local use. Before shared/public use, add authentication, authorization, appropriate TLS and secured Grafana access; the current anonymous-viewer/local prototype configuration is not a public deployment design.
- Consolidate one-off experiment scripts behind a configurable runner and versioned bundle registry. Current bundle checksums and baseline snapshots are good foundations; model/dataset labels and experiment configuration should not require editing multiple hard-coded script paths.
- Commit source/config/docs/tests with data/model exclusions, verify setup from a fresh clone, and run the configured CI on an actual repository. Do not publish research images or model artifacts without appropriate rights.

## Later advances

1. CPU export: benchmark FP32 ONNX Runtime before considering INT8. Preserve the verifier and score/filter semantics and compare end-to-end outputs, recall, false alarms, p95 latency and RAM. Quantization can reduce accuracy; use representative training/validation calibration data and rerun acceptance gates. [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
2. High-resolution inspection: consider SAHI/overlapping tiles when working with larger full-board images. The current AOI photos are already 226 x 226 and smaller than the model input; slicing is not automatically the best next step and can lose context or introduce duplicates. Tune slice/merge policy on validation and include CPU cost. [SAHI documentation](https://obss.github.io/sahi/quick-start/).
3. Reference-assisted AOI: when matching clean references exist, add and evaluate alignment and illumination normalization before difference detection. Reference mode already exists, but automatic registration and factory robustness are not established.
4. Segmentation and defect-area estimates: collect/verify pixel masks first. Existing boxes are not official segmentation masks; pixel area is not a physical micron measurement without camera/scale calibration.
5. Quality monitoring: build a reviewed-label scoreboard and acquisition/appearance drift indicators. Predicted defect counters alone cannot establish model accuracy or manufacturing yield. Start with retrospective alerts and human investigation.

## Suggested order

First fix remaining loader paths and improve the label-review workflow. In parallel, obtain verified clean-board examples and reserve a new acquisition/board-separated final set. Then run one controlled small-defect fine-tuning experiment. After accuracy and evidence improve, extend to nine native classes, optimize CPU inference and strengthen shared deployment. These are proposed next steps; this review did not retrain or alter the installed model.
