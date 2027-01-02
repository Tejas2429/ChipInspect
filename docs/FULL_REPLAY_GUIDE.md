# Full-replay training and constrained checkpoint selection

> The 440-image cohort described here has now been consumed by the [repair comparison](REPLAY_REPAIR_RESULTS.md). Keep this guide as the recorded workflow; do not reuse those images as a fresh acceptance set.

This batch keeps the entire original AOI training set, adds the previously allocated training extension, checks data integrity and split leakage, and selects a saved epoch by recall under a fixed false-alarm budget. All training and evaluation run locally; no paid API or cloud account is required.

## Data checks

```powershell
.venv\Scripts\python.exe -m scripts.validate_dataset data/aoi_full_replay/manifest.json
```

The validator checks file SHA256, decoded RGB duplicates across splits, declared dimensions, finite/in-bounds boxes, supported class IDs, IDs and near-duplicate groups. It rejects EXIF-rotated images until their pixels and labels have been normalized into the same coordinate frame. Known board IDs and capture sessions must also be disjoint across splits. Missing physical identities are reported as unknown, rather than certified independent. Empty mapped annotations and ROI proxies never establish a clean-board label; native unsupported annotations also prevent a clean designation.

Full replay contains 6,144 training records: all 5,120 original examples, including 1,024 ROI negatives, plus 1,024 newer full images. Duplicate training bytes are deduplicated, and conflicting labels/groups for identical bytes are rejected. Validation retains 1,024 full images and 412 ROI proxies. All 440 remaining untouched source images and their 202 ROI proxies are reserved for one final evaluation. These are groups from the same AOI collection; physical-board independence remains unknown.

The 100 final VisA normal images exclude IDs and hashes from every previous local VisA cohort. The original 100 PCB1/2 normal development images are used only for validation selection. No VisA images enter training. They are external assembled-PCB images, not target-camera normal AOI boards.

## Frozen preparation and training

Preparation snapshots the installed model and refuses to overwrite an existing experiment:

```powershell
.venv\Scripts\python.exe -m scripts.prepare_full_replay
.venv\Scripts\python.exe -m scripts.validate_dataset data/aoi_full_replay/manifest.json --output docs/full-replay-pixel-audit.json
.venv\Scripts\python.exe -m scripts.train --data data/aoi_full_replay/data.yaml --model artifacts/models/aoi_full_replay_baseline/best.pt --epochs 4 --imgsz 320 --batch 16 --threads 4 --freeze 10 --optimizer AdamW --lr0 0.0001 --warmup-epochs 0.5 --warmup-bias-lr 0.0001 --save-period 1 --name aoi_full_replay
```

The first ten modules are frozen, matching the earlier AOI training setup. The corrected AdamW bias warmup avoids the previous 667x initial rate spike. Training uses 320-pixel inputs, matching the accepted detector's original training size; candidate inference is fixed at the accepted 416 pixels. Saving every epoch avoids relying on Ultralytics' AP-best checkpoint. Commands record requested settings; the installed runtime and hardware still affect numerical reproducibility.

To create the fresh external-normal cohort, the existing bounded-range downloader supports `--output data/external/visa_full_replay --previous-manifest data/external/visa_conservative/manifest.json --categories pcb3 pcb4 --per-category 50`. Keep the source archive identity and author-normal provenance intact.

## Validation and final gates

```powershell
# Optional while later epochs train; --epoch is one-based. Only completed epochs can be cached.
.venv\Scripts\python.exe -m scripts.full_replay cache-epoch --epoch 1

# Run after all four epochs finish.
.venv\Scripts\python.exe -m scripts.full_replay select
```

Each epoch is evaluated with raw detector scores and with the existing training-only crop verifier. Threshold selection uses validation data only. A qualifying checkpoint must:

- Detect more validation GT boxes than the accepted model.
- Use at most 80% of its false-box count and false-affected image count.
- Keep ROI-proxy flags at zero.
- Add no external-normal development flags or false boxes.

The highest-TP qualifying checkpoint wins, with fewer false boxes/images breaking ties. The search uses a bounded beam and a 0.005 threshold grid, refined uniformly for every candidate before final selection; see `full-replay-calibration-amendment.json`. A regression test demonstrates a valid zero-extra-FP point missed by the older 0.025 steps. The search does not claim a globally optimal operating point. Weight, prediction-cache and manifest hashes are checked, and actual selected predictions must match cached scoring before the winner is frozen. Every configured epoch must exist; `best.pt` alone is insufficient.

If no epoch qualifies, `full-replay-selection.json` records the failure and final inference is blocked. The reserved final dataset stays available for a future properly selected candidate.

```powershell
# Only permitted for a qualifying frozen winner.
.venv\Scripts\python.exe -m scripts.full_replay test
```

The final paired comparison requires a strict TP gain with no increase in false boxes, affected images, ROI flags, or external-normal flags/boxes. Neither failed validation nor failed final evaluation permits promotion. Passing one finite cohort is not a guarantee about future production images; AOI mode still requires human review and supports five shared defect classes.

## Evidence and collecting better data

See `full-replay-protocol.json`, `full-replay-dataset-audit.json`, `full-replay-pixel-audit.json`, and the selection/comparison reports when available. Raw data, weights, run logs and prediction caches stay local and are ignored by Git.

Use the existing review canvas and COCO-with-images export to collect corrected detections. For real target-camera clean boards, record board ID and capture session, explicitly mark labels complete and visually verified clean, and export those labels. Do not relabel an empty detector result as clean. Keep new boards/sessions independent between training and test; the manifest validator can enforce identities once supplied. Real target-camera normal-board false-alarm evaluation remains pending until such images are provided.
