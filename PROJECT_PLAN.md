# ChipInspect: AI-Based Industrial Visual Quality Inspection

Status: implemented local research prototype. See README.md and docs/VALIDATION.md for executed checks, measured model limits, and the inspected-benchmark caveat. AWS and hosted Colab execution remain optional and unvalidated; the anomaly experiment is explicitly experimental.

## 1. Goal and realistic scope

Build a reproducible application that detects and localizes visible PCB defects, records inspections, supports human review, and exposes operational monitoring. Start with PCB images; add a separate component anomaly-detection mode after the first version works.

PCB inspection is relevant to electronics manufacturing, but PCB scans are not semiconductor wafer microscopy. Present this as an industrial inspection prototype. Do not claim wafer inspection, micron resolution, production readiness, or real-time performance without the corresponding data, calibrated imaging hardware, and measurements.

The supplied [Hypernology guide](https://apac.hypernology.net/blog/ai-quality-inspection-for-semiconductor-and-microchip-manufacturing-a-technical-guide) motivates industrial inspection. Its indexed summary was accessible during research, but full article retrieval failed. Its vendor accuracy and optical-resolution claims are not project targets or evidence of this project's performance.

## 2. Free-resource strategy

No paid API, subscription, cloud GPU, industrial camera, or cloud account is required for the core project. Existing laptop, electricity, internet, and storage are assumed available.

The inspected laptop has an Intel Core i5-1235U, approximately 16 GB RAM, and Intel Iris Xe graphics. Use it for development, OpenCV, CPU inference, the API, and a lightweight local dashboard. These are planning assumptions, not measured performance. There is no detected NVIDIA CUDA GPU. Use small models and one training job at a time.

| Component | Choice | Cost and limits |
|---|---|---|
| Development | Python, VS Code, Git | Local tools |
| Image processing | OpenCV, NumPy | Local execution |
| Detection | PyTorch + Ultralytics nano YOLO | Open-source use under applicable AGPL terms |
| Training acceleration | Google Colab free notebooks | Availability and session limits fluctuate; no guaranteed GPU |
| API | FastAPI + Uvicorn | Run locally |
| UI | Streamlit calling FastAPI | Run locally; keep inference in the shared backend |
| Persistence | SQLite + local files | No managed database required |
| Packaging | Docker Desktop Personal + Compose | Free for personal use under its terms |
| Monitoring | Self-hosted Prometheus + Grafana OSS | Local services; no cloud subscription |
| Portfolio | GitHub source, screenshots, demo recording | Keep datasets out of Git; respect asset permissions |
| AWS | Optional later exercise | Time-limited eligibility/credits; outside the core dependency chain |

[Colab's FAQ](https://research.google.com/colaboratory/faq.html) confirms free access with variable limits. Save checkpoints and experiment records outside the disposable runtime and resume interrupted runs. Use Colab for interactive training, not permanent API hosting. If unavailable, continue with the OpenCV baseline and small CPU training experiments.

[Docker Personal](https://www.docker.com/products/personal/) is suitable for personal use. Run [Prometheus](https://prometheus.io/docs/introduction/overview/) and [Grafana OSS](https://grafana.com/oss/grafana/) locally, with short retention to control disk use.

[Ultralytics licensing](https://www.ultralytics.com/license) offers AGPL-3.0 for open-source projects and a separate Enterprise license. Plan to publish the application with the appropriate AGPL terms and keep third-party notices. Dataset terms remain separate from application licensing.

## 3. Datasets and inspection modes

### First release: supervised PCB detection

Use the original [DeepPCB repository](https://github.com/tangsanli5201/DeepPCB). It provides 1,500 aligned tested/template image pairs, boxes for six defect classes, and an official 1,000/500 train/test division.

| Class | Meaning |
|---|---|
| Open | Broken conductive path |
| Short | Unwanted connection between paths |
| Mousebite | Indentation in a conductive edge |
| Spur | Unwanted protrusion |
| Spurious copper | Unwanted isolated copper |
| Pin hole | Hole within a copper region |

Preserve the upstream names and class mapping; pin hole is not the same class as missing drill hole. Convert the upstream 1-based labels to YOLO's 0-based labels and normalize boxes, checking them visually.

The authors restrict this dataset to research use, despite a repository MIT license badge. Some defects were manually added, and the images are aligned, binarized scans. Download from the original source, retain attribution, and provide download instructions rather than republishing the dataset. Performance here does not establish performance on phone photographs, arbitrary PCBs, or factory images.

### Second release: anomaly localization

Use one category, such as transistor, from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). It provides normal training images and normal/defective test images with pixel annotations, under CC BY-NC-SA 4.0 for noncommercial use.

Start with a pretrained-feature method such as [PatchCore in Anomalib](https://github.com/open-edge-platform/anomalib). It models normal appearance and produces anomaly scores and heatmaps. Limit image size and feature-memory sampling to fit resources. Evaluate this mode separately: its scores and metrics are not directly comparable with YOLO detection scores on DeepPCB.

## 4. User workflow and features

1. Select the supported inspection mode and upload a single image or a limited batch.
2. Validate type, decoded image, dimensions, and file size. Reject unsupported or corrupt inputs clearly.
3. Run preprocessing consistent with training. Preserve aspect ratio and original-coordinate mappings.
4. Run the selected model and display boxes, defect labels, confidence scores, and processing time. The anomaly mode displays a heatmap and anomaly score.
5. Show the inspection outcome with the model version and threshold configuration.
6. Save the inspection locally and allow a reviewer to confirm, correct, or flag the result.
7. Export JSON/CSV records and an annotated image.
8. Browse history, filter by outcome/class, and inspect service metrics.

Use outcomes such as defect detected, no defect detected, and review required. A successful no-detection result is not a guarantee that a board is defect-free. Invalid inputs and unsupported imaging conditions must never silently become a pass. Tune confidence thresholds using validation data; model confidence is not a calibrated probability by default.

The MVP includes image upload, trained detection, FastAPI, Streamlit, history, export, and a benchmark report. The subsequent engineering release adds batch inspection, review feedback, Compose, and monitoring. Anomaly detection and simulated conveyor playback are extensions. Label playback as simulation; do not make camera-control or actual conveyor integration a core requirement.

## 5. Architecture

```mermaid
flowchart LR
    UI[Streamlit inspection UI] --> API[FastAPI]
    API --> VAL[Input validation and preprocessing]
    VAL --> DET[PCB detector]
    VAL --> ANOM[Optional component anomaly model]
    DET --> OUT[Result formatting and review policy]
    ANOM --> OUT
    OUT --> DB[(SQLite and local artifacts)]
    OUT --> UI
    API --> MET[Metrics endpoint]
    MET --> PROM[Prometheus]
    PROM --> GRAF[Grafana]
```

Training is a separate offline workflow: source data -> audited split manifest -> label conversion -> train/validation -> frozen model and settings -> held-out evaluation -> deployment artifact. Do not train during an inspection request.

Suggested routes: `POST /inspect`, `GET /inspections`, `GET /inspections/{id}`, `POST /inspections/{id}/review`, `GET /health`, `GET /ready`, and `GET /metrics`. Readiness must reflect whether the model is actually loaded. Add batch jobs after the single-image path is reliable.

Store inspection ID, timestamp, source hash, model version, class mapping version, thresholds, boxes, scores, timing, outcome, artifact paths, and separate reviewer labels. Feedback must be curated before any later retraining.

## 6. Models and experiments

1. Build an OpenCV reference baseline using aligned template subtraction, thresholding, morphology, and connected components. Measure localization and false alarms; it does not automatically provide six defect classes.
2. Fine-tune a nano YOLO detector, starting with 640-pixel inputs and a small batch. The current [Ultralytics detection documentation](https://docs.ultralytics.com/tasks/detect/) supports this workflow. Pin the package, model version, seed, preprocessing, and environment rather than following changing defaults.
3. Run a short smoke experiment first, then a bounded training run with early stopping and resumable checkpoints. Training duration is hardware-dependent.
4. Compare a second small configuration only if it answers a concrete question, such as whether resolution improves tiny-defect recall enough to justify latency.
5. If useful, export to ONNX and compare CPU inference against PyTorch. Check outputs and held-out metrics after export before adopting it.

The OpenCV baseline receives a clean reference image while a single-image YOLO detector does not. Disclose this extra input. Compare class-agnostic localization separately from class-aware detection; do not present incompatible scores as an equal-input leaderboard.

## 7. Evaluation and evidence

Preserve the official 500-image DeepPCB test set. Create train/validation splits from the official training portion, keeping paired images, augmented copies, and identifiable related board/source groups together. Audit duplicate and near-duplicate leakage. If board identity cannot be recovered, disclose that limitation. Record all filenames and seeds in a manifest.

Never select epochs, thresholds, or preprocessing from the test set. Any clean reference images used as negative examples stay with their associated board split. DeepPCB's defective tested images alone cannot estimate a trustworthy false-reject rate for real clean boards; normal-reference evaluation is a limited proxy.

Report:

- Detector mAP@0.5 and mAP@0.5:0.95, with per-class precision/recall and matched-detection confusion analysis.
- Missed defects and false detections at the chosen validation-selected operating threshold.
- False-reject rate on a clearly identified normal set, and defective-image escape rate on held-out defective images. Distinguish these from per-box metrics.
- Anomaly image AUROC, pixel AUROC, and threshold-based recall/false-alarm results, evaluated separately. Reserve validation examples appropriately and document whether any labeled anomalies were used to tune thresholds.
- CPU end-to-end p50/p95 latency, throughput under a stated load, RAM usage, device, image size, warmup, and sample count. Separate model-only timing from API timing.
- Qualitative failure cases and robustness tests for blur, illumination, rotation, and scale, labeled as synthetic stress tests.

DeepPCB's historical benchmark uses an IoU threshold of 0.33. Do not compare those published numbers directly with modern mAP@0.5 or mAP@0.5:0.95.

Record actual results in a benchmark table. No accuracy or FPS promises are made in advance. Keep the final test set out of the dashboard's default showcase examples.

## 8. Monitoring

Expose request count, error count, request latency histogram, inference latency, model readiness, inspection outcomes, and predicted defect counts by class. Avoid inspection IDs and filenames as metric labels, which would create excessive time series.

Grafana should show service availability, traffic, p95 latency, errors, and predicted defect trends. Predicted defect rate is not measured manufacturing yield, and confidence trends do not prove drift. Actual deployed accuracy requires reviewed ground truth. Keep inspection history in SQLite rather than Prometheus.

## 9. Packaging and cloud boundary

Provide a native Python startup path first. Then package the API, UI, Prometheus, and Grafana in Compose with persistent local volumes and documented ports. Offer monitoring as an optional Compose profile to reduce laptop load.

The guaranteed no-subscription demonstration is local execution plus a recording, benchmark, and source repository. Do not promise an always-on free public backend.

[AWS's current Free Tier](https://aws.amazon.com/free/) advertises a Free plan for eligible new customers with up to $200 in credits and a maximum six-month period, ending sooner if credits are used. Existing-account terms may differ. Treat AWS as a later, optional lab, verify account eligibility, stay on the Free plan, and document resource cleanup. Do not make AWS GPU, SageMaker endpoints, or paid infrastructure necessary.

[Hugging Face's current Spaces documentation](https://huggingface.co/docs/hub/en/spaces-overview) says CPU Basic has no hourly cost but creating compute Spaces requires a paid plan; static Spaces are free. Therefore a free live inference Space is not assumed in this plan.

## 10. Implementation schedule

Planning estimate: 60-90 focused hours across about 6-8 weeks at 1.5-2 hours/day on most days. Learning and free GPU availability can extend this.

| Stage | Work | Exit evidence |
|---|---|---|
| Week 1 | Environment, source downloads, license notes, data audit, split and conversion | Audited data manifest and rendered label examples |
| Week 2 | OpenCV baseline, YOLO smoke run and training | Saved checkpoints, configs, validation results |
| Week 3 | Evaluation, error analysis, threshold selection, optional CPU export | Reproducible benchmark and failure gallery |
| Week 4 | FastAPI, Streamlit, history and export | Single-image end-to-end demonstration |
| Week 5 | Batch handling, reviewer labels, malformed-input checks, Compose | Repeatable local startup and persistence checks |
| Week 6 | Prometheus, Grafana, small load exercise, documentation | Dashboard, service measurements, demo recording |
| Weeks 7-8 | Optional transistor anomaly mode and optional AWS lab | Separate evaluation and documented deployment limits |

If time is tight, complete through Week 4 before adding extensions. Validate real inference, class mappings, saved history after restart, input failures, model-load failure, export behavior, and metrics using representative requests. Use mocks only for focused integration checks, and label them.

## 11. Suggested repository structure

```text
app/                 FastAPI routes, schemas and service startup
core/                Shared preprocessing, inference and decision policy
ui/                  Streamlit frontend
training/            Training configs and Colab notebook
scripts/             Source preparation, label conversion and evaluation
configs/             Dataset, model and threshold settings
monitoring/          Prometheus config and Grafana provisioning
tests/               Meaningful API, conversion and persistence checks
docs/                Architecture, dataset/model cards, benchmark and demo
data/                Ignored local datasets
artifacts/           Ignored local weights, inspection files and database
compose.yaml
Dockerfile
README.md
PROJECT_PLAN.md
```

## 12. Certification connection and completion criteria

Pair AI learning with leakage prevention, transfer learning, precision/recall, and error analysis. Pair cloud learning with containers, health checks, storage, access boundaries, and cost controls. Use available coding assistants for explanations and review, but the application needs no Claude or other paid model API. Certificates demonstrate learning; the benchmark and working application demonstrate implementation.

The completed portfolio should contain reproducible data preparation, a trained model with measured held-out results, a working local application, persistent history, exports, monitoring, clear license notes, a short demo, and documented failure cases. Add only measured results to a resume. A suitable initial description is: "Built an industrial visual inspection prototype using PyTorch, OpenCV, FastAPI, Docker, Prometheus, and Grafana, with localized PCB defect predictions and human review."
