# Architecture and trust boundaries

Training is offline. The inference service loads immutable model files once at startup. The Streamlit UI sends every inspection, review and export request to FastAPI rather than running its own model. Models are never uploaded by an inspection user.

The separate `aoi` path loads `artifacts/models/aoi` through the same checksum-verified predictor. It requires the AOI input-domain metadata, a five-class supported subset and a validation-frozen operating point before serving. It receives raw AOI RGB photographs and uses no DeepPCB patch verifier. Untrained pin_hole outputs are filtered even from raw proposals. AOI results always require review because defect coverage and clean-board behavior remain incomplete. The original `yolo` mode is unchanged. Settings support `CHIPINSPECT_AOI_MODEL_DIR`; prediction history records `mode=aoi` and `class_mapping_version=dspcbsd-common5-v1`.

The latest `aoi` bundle adds its own AOI-trained patch verifier at 416-pixel proposal inference, using the same checked feature schema and artifact loader. Its training data is the original AOI training partition only. Score rules are saved with inspections, and readiness reports verifier availability and input size. Recall candidates are selected on validation, then accepted for installation only if a previously untouched paired holdout shows increased TP and no increase in FP boxes, FP-flagged full images or proxy flags. The rejected resolution-only candidate is retained separately. Training prediction lists are explicitly chunked before loading, so a list input cannot accidentally become an unbounded batch.

The current YOLO path generates proposals at confidence 0.05, scores original-resolution crops with an optional CPU patch verifier, and applies validation-fitted per-class thresholds to the combined ranking score. The verifier is trained from paired defect/normal training crops and hard negatives, but uses only the inspected image at inference. The model bundle checks the verifier checksum, feature schema and class mapping. A missing or corrupt verifier makes that pipeline unavailable rather than silently bypassing verification. The predictor lock covers both proposal generation and verification.

```mermaid
flowchart LR
    U[Local Streamlit dashboard] --> A[FastAPI]
    A --> V[Decode and validate image]
    V --> R[OpenCV reference detector]
    V --> Y[Calibrated six-class YOLO]
    V --> N[Optional normal patch bank]
    R --> P[Outcome and annotation]
    Y --> P
    N --> P
    P --> S[(SQLite record and local PNG files)]
    A --> M[Bounded-label metrics]
    M --> Q[Prometheus]
    Q --> G[Grafana]
```

## Readiness and outcomes

`/health` proves that the HTTP process is alive. `/ready?mode=yolo` proves the requested model loaded with the required metadata, matching checkpoint classes and checksum. Reference comparison remains available if a trained model is absent, but requests for the unavailable model return 503; there is no silent fallback.

Image validation checks decoded format, byte size and dimensions. PCB quality heuristics flag low contrast and color inputs unlike the demonstrated binarized scans. They are conservative hints, not an out-of-distribution detector. Outcomes are predictions and do not authorize physical product disposition.

YOLO inference is serialized within one process because its predictor keeps mutable state; the API moves blocking work to worker threads so other HTTP routes remain responsive. The anomaly predictor also has a lock. The recommended laptop deployment uses one API worker and a maximum batch of ten images. Batch responses retain valid records while reporting per-file decoding errors. Batch count/aggregate size violations are rejected before inference.

## Persistence and feedback

SQLite uses WAL and short connections with a busy timeout. Every inspection has a UUID, UTC time, original image hash, model version, thresholds, detections, timing, source filename and output artifact references. PNGs are written to a UUID-specific directory before inserting the record; failed inserts remove that new directory. Filenames are display metadata and never determine a filesystem path. History queries are parameterized.

Reviewer labels and corrected boxes live separately from predictions. Each review now appends a SQLite `review_events` row; update/delete triggers preserve those events, while `inspections.review` retains the latest review for backward compatibility. Existing last reviews migrate once as legacy snapshots. Events include the self-reported reviewer, UTC time, completeness, visual label status and optional board/session IDs. This is an application audit trail, not authenticated reviewer identity or protection against database administrators. No automatic retraining is triggered.

The canvas editor returns native-coordinate boxes for independent server validation. COCO export joins the latest review event in one database snapshot, includes only explicit complete non-uncertain clean/defective labels, and records event IDs and hashes. Empty correction lists alone are never clean labels. JSON/image ZIP exports are bounded and paginated; semantic labels use a versioned union taxonomy without expanding detector coverage. Clean-image evaluation accepts source-labeled full normal images or explicit complete human-reviewed clean COCO packages and rejects ROI proxies.

CSV exports escape formula-like source filenames. Exports are bounded to 10,000 records with the cap disclosed. Images and records are local and persistent; no automatic data-retention deletion is configured.

## Monitoring and scope

Prometheus counters reset with process restarts; SQLite history does not. Metrics use bounded labels such as route pattern, mode, outcome and class, never filename or inspection ID. The Grafana dashboard describes predicted outcomes rather than ground-truth yield. Alert rules are evaluated by Prometheus; external notifications are not configured.

Native servers and Compose published ports bind to loopback. This local research application has no authentication/authorization or production multi-tenant isolation. Add those controls before any public or shared-network deployment. AWS resources and paid services are not created by this project.
