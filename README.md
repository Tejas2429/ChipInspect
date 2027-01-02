# ChipInspect

## Latest localization-aware repair

The earlier 20% false-alarm reduction gate was stricter than the no-increase goal. A localization-aware verifier qualified on validation and was tested once on the reserved **440 images**: recall **37.87% → 42.16%**, false boxes **25 → 28**. The candidate was rejected; the accepted model remains installed. **111 Windows tests passed; Linux passed 99 with 12 local-data skips.** [Diagnosis, changes and complete comparison](docs/REPLAY_REPAIR_RESULTS.md).

## Full-replay training and checkpoint gates

The new workflow audits image/label integrity and split leakage, retains all original training examples, saves every epoch, and selects by recall within strict false-alarm limits. **105 Windows tests and 93 Linux tests passed** (12 Linux tests skipped missing local data/models). Four epochs and eight validation profiles were evaluated; none met the full gate, so the accepted model remained installed. The reserved cohort was subsequently evaluated in the localization-aware repair above. [Workflow and commands](docs/FULL_REPLAY_GUIDE.md) Â· [Measured results](docs/FULL_REPLAY_RESULTS.md).

## Fine-tune regression investigation

The AdamW bias-warmup bug is fixed and **82 tests pass**. Two new fresh-data recovery rounds failed the complete recall/false-alarm gate: the first gained recall but increased false boxes; the conservative second matched the current model. The accepted AOI model remains installed. [Diagnosis, both comparisons and limitations](docs/AOI_REGRESSION_RECOVERY.md).

A local industrial visual-inspection prototype using **OpenCV, PyTorch/YOLO, FastAPI, Streamlit, SQLite, Docker, Prometheus and Grafana**. No paid API, subscription, cloud account, or camera is required. PCB inspection is adjacent to semiconductor manufacturing; this project does not inspect wafers or establish micron-level resolution.

## Next batch: review tools and clean-image evaluation

The legacy calibration/cache loaders now use explicit bounded batches. Reviews support a visual draw/move/relabel/remove editor, append-only revision history, reviewer and optional board/session IDs, explicit complete clean/defective labels, and COCO JSON/image-ZIP export. Uncertain/incomplete labels are excluded; saving a review does not retrain automatically.

A free author-labeled VisA normal-PCB benchmark now provides a separate external clean-domain check: 100 development images (PCB1/2) and 100 final images (PCB3/4). The retained model flagged **2/100 final normal images**. Target-camera clean-board FPR is still unknown; these images come from another acquisition domain.

The controlled two-epoch fine-tune was **rejected**. On the same 512 new AOI images, current/candidate box recall was **39.62% / 31.63%**, with **19 / 31 false boxes**. The accepted verifier model remains installed. [Full batch results, clean-image intervals and usage](docs/NEXT_BATCH_RESULTS.md).

In History, use **Export complete reviewed labels**. API: `/inspections/{id}/reviews`, `/labels/export`, and `/labels/export?include_images=true` (limit/offset supported, package cap 64 MiB). Human-reviewed clean packages can be evaluated with `scripts.evaluate_clean_boards --reviewed-coco ... --image-root ... --output ...`.

## Accepted AOI recall model

The installed AOI mode now uses a **real-AOI-trained patch verifier**, 416-pixel inference and class-specific thresholds. The verifier was fitted on 26,947 training-only crops using free local CPU resources. YOLO weights are unchanged.

| Same 485 newly held-out AOI images | Previous AOI model | Updated AOI model |
|---|---:|---:|
| Defect-box recall, IoU 0.5 | 34.95% | 38.50% |
| Precision | 82.74% | 92.38% |
| False boxes | 39 | 17 |
| Images containing false boxes | 34 | 16 |
| Annotation-free crop proxy flags | 0 / 200 | 0 / 200 |

The fresh no-increase gate passed: higher box recall with fewer false boxes and affected images, and no additional crop flags. This is finite-holdout evidence, not a guarantee for future production. Target-camera clean-board FPR remains unavailable; separate external normal-PCB checks are reported in the later comparisons. Recall remains inadequate for automatic factory acceptance; five classes only, with mandatory review. The earlier resolution-only candidate failed fresh false-alarm checks and was never installed. [Full experiment, failed candidate and limitations](docs/aoi-verifier-v3-comparison.md).

Select **Real AOI defect detector (research)** in the dashboard, or use API `mode=aoi`. The installed bundle contains its checksum-verified `verifier.joblib`/`verifier.json` alongside weights and metadata. Model scores combine detector and verifier scores and are not calibrated probabilities. Higher resolution and verification add CPU work.

## AOI-specific training baseline

The separate **Real AOI defect detector (research)** mode fine-tunes YOLO11n on 4,096 real DsPCBSD+ photographs and 1,024 annotation-free crop negatives, using local CPU only. The original scan detector remains available.

| Same 512 fresh AOI images, five shared classes | Existing model | AOI-trained model |
|---|---:|---:|
| Defect-box recall at IoU 0.5 | 0.53% | 36.49% |
| Precision | 2.97% | 83.87% |
| False boxes per full image | 0.191 | 0.078 |
| Annotation-free crop proxy flags | 1 / 203 | 0 / 203 |

False boxes fell from 98 to 40 (59% fewer). The final groups exclude the previously inspected external test groups; validation alone selected the checkpoint and threshold. This is a fresh holdout from the same AOI collection, not evidence of another factory's performance. **There are no verified clean full-board images, so clean-board false-alarm rate remains unmeasured.** Recall remains inadequate for automatic acceptance; four native AOI defect types and pin_hole are unsupported in this five-class mode. All AOI outcomes require review. See [the full training comparison](docs/aoi-training-comparison.md).

In the dashboard, choose **Real AOI defect detector (research)**. API clients use `mode=aoi`; readiness is `/ready?mode=aoi`. The default **AI defect detector** remains the original DeepPCB scan pipeline.

## Earlier DeepPCB improvement and external transfer failure

**Fresh external test found poor generalization.** On 512 DsPCBSD+ AOI photographs, raw recall was 1.15% for the previous model and 1.54% for the improved model. The earlier DeepPCB improvement below does not transfer to this camera domain. See [the external comparison](docs/external-comparison.md) for diagnostic-only preprocessing experiments, final results, taxonomy and overlap audit. There are no verified clean external images, so external clean-image false-alarm rate is unavailable. YOLO now requires manual review for mismatched dimensions/tones; those heuristics cannot establish that an input is safe. Experimental preprocessing is not installed.

The installed pipeline adds a small CPU patch verifier (NumPy HOG/local appearance + scikit-learn ExtraTrees) and class-specific operating thresholds. It still receives **one image**, with no clean reference at inference. Training used 20,600 paired training crops plus 526 mined clean-training false detections; validation alone selected the candidate and thresholds. No new paid tools or cloud compute were used.

| Same 1,000-image development benchmark | Previous | Updated |
|---|---:|---:|
| Defect-box recall, IoU 0.5 | 56.7% | 65.4% |
| Clean-template false alarms | 11.0% | 2.4% |
| Detection precision | 89.3% | 92.1% |

See [the paired comparison](docs/recall-comparison.md) and its JSON for per-class results, latency, image hashes, failures and the AP protocol. This benchmark was previously inspected, so these are development results rather than an independent generalization claim. Residual missed defects and the experimental anomaly mode still preclude production acceptance claims.

Reproduce the verifier experiment with `scripts.cache_predictions --split train`, `scripts.train_verifier`, `scripts.refine_cache` on validation predictions, and `scripts.calibrate_classes --min-precision .94 --max-normal-fpr .05`. Fit the verifier on training crops only. `docs/recall-experiment-selection.json` records all validation candidates. `scripts.compare_models` evaluates a frozen candidate against `artifacts/models/pcb_before_recall` on the same images; `scripts.publish_comparison` checks improvement and promotes the recorded candidate. Keep validation/test roles intact. The earlier YOLO-only training recipe below rebuilds the detector component, not this complete verifier bundle.

Model bundles now include `verifier.joblib` and `verifier.json` when verification is enabled. Their checksum and feature schema are checked at startup. Load only locally trusted model artifacts; inspection users cannot upload executable model files. Pipeline versions include operating thresholds, image size and the verifier checksum. Class scores are uncalibrated ranking scores, not probabilities.

## What works

- Single-image and bounded batch inspection through the same FastAPI backend.
- Six-class trained PCB detector, when the local trained artifact is installed.
- OpenCV clean-reference comparison, available without training, producing class-agnostic regions.
- Optional normal-image feature-bank anomaly detection, with a heatmap and a separately fitted threshold.
- Image validation, honest unavailable-model status, annotated images, and JSON/CSV exports.
- SQLite inspection history, filters, paging, and separate reviewer labels/corrected boxes.
- Local native startup, CPU-oriented Docker image and Compose stack, Prometheus metrics and provisioned Grafana dashboard.
- Reproducible dataset conversion, train/validation split, training, calibration, evaluation and automated tests.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for scope and [docs/VALIDATION.md](docs/VALIDATION.md) for measured checks and limitations. There are no hard-coded accuracy claims or fabricated detections.

## Start on this Windows laptop

Dependencies are already installed in `.venv`. From the project folder:

```powershell
.\scripts\start.ps1
```

Open **http://127.0.0.1:8517** for the dashboard and **http://127.0.0.1:8017/docs** for the API. Use the local validation-example button to try a downloaded PCB scan. Reference comparison needs the matching clean template. Uploads accept PNG/JPEG/BMP, up to 8 MiB and 12 megapixels each; batches accept at most ten images and 32 MiB of image data.

```powershell
.\scripts\stop.ps1
```

The launcher refuses to take over occupied ports. Use `-ApiPort` and `-UiPort` for different ports. Do not run the native and Docker launchers on the same ports at the same time.

## Clean installation

Install Python 3.12 and Git first. Then:

```powershell
.\scripts\setup.ps1
```

The tested CPU PyTorch versions are recorded in `requirements-cpu.txt`; `requirements.lock` pins the other installed libraries. For manual setup on Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.lock
python -m uvicorn app.main:app --host 127.0.0.1 --port 8017
# In another activated terminal:
CHIPINSPECT_API_URL=http://127.0.0.1:8017 python -m streamlit run ui/dashboard.py --server.port 8517
```

CPU wheels in the exact lock target supported desktop/server platforms; other architectures may need the platform-specific official PyTorch install command. Use Python 3.11-3.13 for the application; the recorded environment uses 3.12.

## Data preparation

DeepPCB is research-only. Download from the original author, not a paid repackaging site:

```powershell
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB
.venv\Scripts\python.exe -m scripts.prepare_data
.venv\Scripts\python.exe -m scripts.add_clean_examples
.venv\Scripts\python.exe -m scripts.prepare_demo
```

The prepared data contains **752 train / 248 validation / 500 official test** images with seed 42. Whole source folders are separated between train and validation. The official test has source-folder overlap with trainval, so this is not a guarantee of unseen-board generalization. Tested-image exact hashes are checked for duplicates. Source folder is not guaranteed board identity, and near-duplicate crop leakage cannot be excluded. The manifest records every input and hash. The converter refuses to overwrite an existing prepared dataset; choose `--output` for a new experiment.

Classes are `open`, `short`, `mousebite`, `spur`, `spurious_copper`, `pin_hole`. Upstream labels 1-6 become 0-5; pin hole is not missing drill hole. Original dataset images include manually added defects and binarized industrial scans. Phone photos are outside the demonstrated domain.

## Train, calibrate and evaluate

The laptop run uses a frozen YOLO11n backbone and 416-pixel inputs to bound CPU cost:

```powershell
.venv\Scripts\python.exe -m scripts.train --epochs 20 --imgsz 416 --batch 8 --threads 4 --name pcb_cpu_416
.venv\Scripts\python.exe -m scripts.calibrate --weights runs/pcb_cpu_416/weights/best.pt --data data/pcb_with_normals --imgsz 416
.venv\Scripts\python.exe -m scripts.evaluate --data data/pcb_with_normals
```

The normal-inclusive dataset has 1,504 training / 496 validation / 1,000 test images, preserving original split membership and adding each matching clean template as an empty-label negative. Exact normal-image duplicates across split boundaries are audited and excluded from training/calibration. The trainer selects its best checkpoint from validation only. Calibration chooses maximum validation F2 at IoU 0.5 among thresholds meeting a normal-validation false-reject target of 10%, when feasible; this is a prototype operating-point target, not a production acceptance guarantee. Metadata records whether the target was met. The matching checkpoint, class map, threshold, image size and checksum are installed together in `artifacts/models/pcb`. The API rejects incompatible or tampered artifacts and never substitutes COCO objects for PCB defects. Restart the API after installing/replacing a model.

The first local experiment trained only on defective tested images and achieved mAP@0.5 0.8668, but falsely flagged 63.6% of clean test templates. Its report is preserved in `docs/benchmark_initial.json`. That finding led to adding clean negatives and a four-epoch warm-start follow-up, `runs/pcb_clean_negatives`, from the first checkpoint. The final benchmark is therefore **previously inspected**, not a fresh external holdout. Threshold selection for the follow-up still uses validation only. Independent real-world data is required before claiming generalization.

For the exact follow-up, warm-start with `--model artifacts/models/pcb_initial/best.pt --epochs 4 --name pcb_clean_negatives`. Calibrate both the initial and follow-up checkpoints on `data/pcb_with_normals` into separate candidate directories, then run `scripts.select_model --candidates <initial-calibrated-dir> <follow-up-calibrated-dir>`. It prefers candidates meeting the normal-validation target, then higher validation F2. `docs/model-selection.json` records the decision without using test metrics. Never install an uncalibrated checkpoint directly into the API.

Resume an interrupted, unfinished run with `--resume runs/<run>/weights/last.pt`. A completed stripped checkpoint may not be resumable. Use a new run name to keep independent experiments separate.

For stronger tiny-defect results, use the free training notebook [training/colab.ipynb](training/colab.ipynb) with 640-pixel inputs and more epochs, subject to GPU availability. Save model/configs to your own Drive and download the final artifact. Do not use Colab as a permanent API server. The notebook does not require paid services.

Do not repeatedly tune against the test benchmark. For new model selection use validation and reserve a new final holdout if earlier test results informed changes. The report separates mAP, operating-threshold precision/recall, and class-agnostic localization. DeepPCB's published IoU-0.33 numbers are not directly comparable with this project's IoU-0.5 or COCO-style mAP results. Clean-template false-reject results are proxies, not real factory clean-board performance.

Evaluation saves the first six failure examples with separate prediction and ground-truth overlays in `artifacts/failure-gallery/<split>`. These are local research artifacts, not bundled public dataset images. Their paths and missed/false box counts are recorded in `docs/benchmark.json`.

## Optional anomaly model

This is a compact **random-sampled ResNet18 patch bank**, inspired by PatchCore; it is not the complete PatchCore implementation. Fit only on normal images and calibrate using held-out normal images of the same product and imaging conditions:

```powershell
.venv\Scripts\python.exe -m scripts.prepare_pcb_normals
.venv\Scripts\python.exe -m scripts.fit_anomaly --normal-dir data/pcb_normals/train --validation-dir data/pcb_normals/val
.venv\Scripts\python.exe -m scripts.evaluate_anomaly
```

The included experiment learns normal PCB templates. For transistor/component work, obtain the corresponding [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) data under its noncommercial terms and supply independent normal train/validation folders. Fit a **separate** artifact and evaluate it with that domain's held-out labels. Do not call PCB results an MVTec benchmark. Anomaly scores are distances, not probabilities; the heatmap uses a visual scale relative to the fitted threshold.

**Measured limitation:** the current PCB anomaly trial scored image AUROC 0.50488, close to random ranking, with only 2.8% defective-image recall at its fitted threshold. It is an experimental visualization, not a dependable PCB detector. Anomaly-mode outcomes always require manual review. Use the supervised YOLO mode for the main evaluated inspection workflow.

## Docker and monitoring

Start Docker Desktop. Install/train the model locally first so Compose can mount its artifacts. Then:

```powershell
docker compose --profile monitoring up --build -d
```

- Dashboard: http://127.0.0.1:8517
- API: http://127.0.0.1:8017/docs
- Prometheus: http://127.0.0.1:9097
- Grafana dashboard: http://127.0.0.1:3007/d/chipinspect-overview

Grafana allows anonymous read-only viewing on the local interface. Editing uses its initial local admin login (`admin` / `admin`) and normal initial password setup. Do not expose these research services publicly. Optional monitoring profiles reduce the default laptop load. Prometheus keeps seven days of metrics; inspection records live separately in SQLite. Alerts are evaluated locally; no paid alert-delivery service is configured.

```powershell
docker compose ps
docker compose logs --tail 50
docker compose down
```

`down` preserves volumes and the host artifacts folder. The Docker image does not bundle research datasets. `scripts.prepare_demo` creates an ignored local validation-example pack that Compose mounts read-only into the UI; other images can be uploaded normally.

Monitoring reports traffic, errors, latency, readiness and predicted defect counts. Predictions are not measured yield, and confidence changes alone do not establish drift. Deployed accuracy requires reviewed ground truth.

## Tests and live verification

```powershell
.venv\Scripts\python.exe -m pytest -q --cov=app --cov=core --cov-report=term-missing
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m scripts.smoke_test
```

Unit/integration tests use controlled image fixtures for upload handling, annotation, coordinates, matching, state persistence, export safety, batch failures, model readiness and anomaly artifact round trips. UI tests use a real temporary FastAPI process. The live smoke script uses actual validation images and the installed trained detector, including concurrent requests. These checks do not replace the held-out model benchmark.

## Configuration and API

Environment variables: `CHIPINSPECT_ARTIFACTS`, `CHIPINSPECT_MODEL_DIR`, `CHIPINSPECT_ANOMALY_DIR`, and UI-only `CHIPINSPECT_API_URL` plus `CHIPINSPECT_PUBLIC_API_URL`. The internal API URL is used by the UI server; the public URL is used for browser links, which matters inside Docker. Default paths resolve against the source project, not the caller's working directory. Local SQLite and image artifacts persist across restarts. The model is loaded once per API process; use a single worker for this laptop.

| Route | Purpose |
|---|---|
| `GET /health` | API process health |
| `GET /ready?mode=yolo` | Actual readiness of a requested inspection mode |
| `GET /models` | Available methods and installed versions |
| `POST /inspect` | Multipart `file`, `mode`, optional `reference` |
| `POST /inspect/batch` | Multipart repeated `files`, `mode`, optional shared `reference` |
| `GET /inspections` | Paged history, outcome/mode/class filters |
| `GET /inspections/{id}` | Full record and separate review |
| `GET /inspections/{id}/image` | Original or annotated PNG |
| `POST /inspections/{id}/review` | Review verdict, notes and optional corrected boxes |
| `GET /exports/json` / `csv` | Up to 10,000 matching records; JSON reports total and CSV headers disclose the cap |
| `GET /metrics` | Bounded-label Prometheus metrics |

An outcome of `no_defect_detected` is not a manufacturing pass certificate. Blank/unsupported-looking PCB input triggers a review warning. Automated quality heuristics cannot reliably identify every out-of-domain image. Keep the system under human supervision.

## Cost and licensing

Existing hardware, internet and electricity are assumed. Local execution and the stated open-source workflow have no service subscription. AWS is an optional future cloud lab, not an implemented or required dependency. No cloud deployment or paid account has been created.

Source is AGPL-3.0-or-later; third-party data/weights keep their own terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Do not publish raw research data or private inspection records. Add actual benchmark results, not planned metrics, to your resume.
