# Full-replay implementation and results

> Historical snapshot: the reserved cohort was later evaluated once in the [localization-aware repair](REPLAY_REPAIR_RESULTS.md). It is no longer an untouched test set.

No checkpoint passed the strict validation gate. Final data were not evaluated; the accepted model remains installed.

## Implemented

- Dataset audit: file/decoded-pixel identity, hashes, dimensions, finite/in-bounds labels, known board/session split leakage, EXIF frame consistency, and explicit clean-image provenance.
- Full replay: all 5,120 original examples retained, plus 1,024 newer full images; 1,024 ROI proxies remain in training. Conflicting duplicate labels/groups/clean semantics fail validation.
- Four training epochs with first ten modules frozen, corrected AdamW warmup, and every epoch saved. Training uses 320 pixels; all operating-point comparisons use 416.
- Raw and existing-verifier profiles for every saved checkpoint. Selection uses TP under a 20% validation FP-box/image margin, zero proxy flags, and no extra clean development alarms. Finer 0.005 threshold steps apply uniformly, with a tested regression against coarse thresholds.
- Hash-checked validation caches, actual cache/inference parity before selection, and a gate that prevents final inference if no checkpoint qualifies. AP-best alone is insufficient.

## Same validation cohort

1024 full images, 1114 shared-class GT boxes, 412 ROI proxies and 100 external normal development images. The installed baseline detects 409 GT boxes with 46 false boxes across 40 images. Checkpoint budgets are at most 36 false boxes and 32 affected images, plus zero ROI/clean-development flags.

| Epoch | Profile | TP | Recall | False boxes | FP images | Qualified |
|---|---|---:|---:|---:|---:|---|
| 1 | raw | 305 | 27.38% | 36 | 32 | no |
| 1 | verified | 363 | 32.59% | 36 | 32 | no |
| 2 | raw | 314 | 28.19% | 33 | 32 | no |
| 2 | verified | 376 | 33.75% | 35 | 32 | no |
| 3 | raw | 295 | 26.48% | 33 | 32 | no |
| 3 | verified | 351 | 31.51% | 34 | 32 | no |
| 4 | raw | 327 | 29.35% | 34 | 32 | no |
| 4 | verified | 373 | 33.48% | 34 | 32 | no |

## Reserved final cohort

The 440 previously untouched AOI source images, 202 ROI proxies and 100 new VisA author-normal images remain unevaluated. Do not treat these as failed or consumed test results; no final model inference was permitted. They remain a reserved cohort for a future qualifying validation candidate.

## Verification and limits

Windows: 105 passed in 46.53s. Linux source-only checkout: 93 passed, 12 skipped in 62.65s (0:01:02). Skips cover missing local datasets/models, which remain excluded from Git. Ruff passed. Prepared labels, file hashes, decoded pixels and split identities passed their recorded audits.

Target-camera verified-clean boards are still unavailable. VisA is an external assembled-PCB normal check, and ROI proxies are not clean boards. All AOI data are from the same collection with physical-board/session identity unavailable; group disjointness is not proof of another factory's generalization. Five shared classes and mandatory review remain unchanged. This implementation does not claim nine-class support or recover detail absent from native-resolution images.

See [workflow and commands](FULL_REPLAY_GUIDE.md), [protocol](full-replay-protocol.json), [label audit](full-replay-dataset-audit.json), [pixel audit](full-replay-pixel-audit.json), [final audit](full-replay-final-audit.json), [calibration amendment](full-replay-calibration-amendment.json), and [checkpoint selection](full-replay-selection.json). No paid compute or inference API was used.
