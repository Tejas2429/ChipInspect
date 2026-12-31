# Recall and false-alarm comparison

Previously inspected development benchmark; candidate selected using validation only. No independent generalization claim.

Both methods receive the same single image, no clean reference at inference

| Metric | Previous | Candidate |
|---|---:|---:|
| recall | 0.5669 | 0.6538 |
| precision | 0.8927 | 0.9215 |
| f1 | 0.6934 | 0.7649 |
| f2 | 0.6115 | 0.6941 |
| normal_false_reject_rate | 0.1100 | 0.0240 |
| defective_image_escape_rate | 0.0180 | 0.0060 |
| 101-point map50 | 0.8029 | 0.8297 |
| 101-point map50_95 | 0.5181 | 0.5377 |

101-point interpolated AP, confidence-ranked greedy box matching, IoU 0.50:0.05:0.95, shared detector proposal floor 0.05, max 300 proposals/image; not the previous Ultralytics evaluator

Timing includes detector proposals and optional verifier at a common proposal floor; excludes image decode, annotation, persistence and HTTP. One warmup per method. CPU load and device affect timings.

The clean images are curated templates, not production clean boards. Source-board overlap, group correlation and repeated benchmark inspection limit generalization claims. No test thresholds were searched.

Full per-image outcomes, source hashes, per-class metrics and latency: `recall-comparison.json`. Six paired example overlays: `artifacts/recall-comparison`.
