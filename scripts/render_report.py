"""Render measured JSON/XML evidence into a concise, reproducible Markdown report."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    benchmark = json.loads(Path("docs/benchmark.json").read_text())
    anomaly = json.loads(Path("docs/anomaly-benchmark.json").read_text())
    smoke = json.loads(Path("docs/live-smoke.json").read_text())
    stack = json.loads(Path("docs/stack-verification.json").read_text())
    xml = ET.parse("docs/test-results.xml").getroot()
    suites = list(xml.iter("testsuite"))
    totals = {
        name: sum(int(s.get(name, 0)) for s in suites) for name in ["tests", "failures", "errors", "skipped"]
    }
    lines = [
        "# Validation and measured results",
        "",
        "These are executed local checks, not target metrics. The model benchmark is a research PCB-scan benchmark, not factory validation.",
        "",
        "## Application",
        "",
        f"- Windows automated tests: {totals['tests']} collected; {totals['failures']} failures, {totals['errors']} errors, {totals['skipped']} skips.",
        f"- Real live-model smoke: {smoke['validation_images']} validation scans, {smoke['real_yolo_detections']} predicted regions.",
        f"- Clean live examples: {smoke.get('clean_without_detections', 0)} of {smoke.get('clean_validation_images', 0)} templates without predicted defect regions (small software smoke sample, not the quality benchmark).",
        f"- Concurrent API requests: {smoke['concurrent_successes']} successful at concurrency {smoke['concurrency']}.",
        f"- Annotated-image retrieval, review, exports, malformed upload and metrics: {smoke['image_review_export_bad_upload_metrics']}.",
        f"- HTTP end-to-end p50 / p95: {smoke['api_end_to_end_latency']['p50_ms']:.1f} / {smoke['api_end_to_end_latency']['p95_ms']:.1f} ms (small validation sample).",
        f"- Docker monitoring: API readiness {stack['api_model_ready']}; Prometheus scrape up {stack['prometheus_scrape_up']}; Grafana dashboard provisioned {stack['dashboard_provisioned']}.",
        f"- Docker restart preserved the saved inspection and PNG: {stack.get('docker_restart_history_persistence', 'not checked')}.",
        "",
        "The test suite includes controlled fixtures for request correctness, a real temporary API for UI tests, actual dataset conversion, anomaly save/load checks, and the installed trained PCB model. Synthetic fixtures do not count as model-quality evidence.",
        "",
        "## PCB development benchmark",
        "",
        f"Evaluation split: {benchmark['split']}, {benchmark['images']} defective scans plus {benchmark.get('normal_images_evaluated', 0)} clean templates. Confidence threshold selected on validation: {benchmark['model_metadata']['confidence_threshold']}.",
        "",
        benchmark.get("evaluation_status", "Original official held-out test benchmark"),
        "Paired comparison with the previous deployed model: `recall-comparison.md` and `recall-comparison.json`.",
        "",
        "| Metric | Measured |",
        "|---|---:|",
        f"| mAP@0.5 | {benchmark['standard_detection_metrics']['map50']:.4f} |",
        f"| mAP@0.5:0.95 | {benchmark['standard_detection_metrics']['map50_95']:.4f} |",
        f"| Clean-template false-reject proxy | {benchmark['clean_reference_false_reject_proxy']['yolo']:.4f} |",
        f"| Defective-image no-detection escape rate | {benchmark['defective_image_escape_rate']['yolo']:.4f} |",
    ]
    linux_report = Path("docs/linux-test-results.xml")
    if linux_report.exists():
        linux_suites = list(ET.parse(linux_report).getroot().iter("testsuite"))
        linux_tests = sum(int(s.get("tests", 0)) for s in linux_suites)
        linux_failures = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in linux_suites)
        lines.insert(
            8,
            f"- Linux Docker tests: {linux_tests} executed, {linux_failures} failures/errors; trained-model case excluded from this subset and exercised separately on Windows and through the live Docker API.",
        )
    for key in ["precision", "recall", "f1", "f2"]:
        lines.append(
            f"| Operating {key} at IoU 0.5 | {benchmark['operating_metrics']['yolo_class_aware'][key]:.4f} |"
        )
    if benchmark.get("ap_method"):
        lines += [
            "",
            "AP protocol: " + benchmark["ap_method"],
            "Class thresholds and optional verifier settings are recorded in model metadata. The scalar confidence field is the minimum class score threshold.",
        ]
    lines += ["", "| Class | Precision | Recall | Missed boxes | False boxes |", "|---|---:|---:|---:|---:|"]
    for name, metrics in benchmark["per_class"].items():
        lines.append(
            f"| {name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['fn']} | {metrics['fp']} |"
        )
    lines += [
        "",
        (
            "Paired current/candidate overlays where outcomes differ: `artifacts/recall-comparison`. Full per-image outcomes and source hashes: `recall-comparison.json`."
            if benchmark.get("comparison_report")
            else "Failure overlays: first six failing images in `artifacts/failure-gallery/test`, with paired prediction/ground-truth PNGs."
        ),
    ]
    lines += [
        "",
        "## Class-agnostic localization comparison",
        "",
        "Reference comparison receives an aligned clean template. YOLO receives one image. These are not equal-input systems; this table compares localization only.",
        "",
        "| Method | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    for key in [
        k for k in ["reference_localization", "yolo_localization"] if k in benchmark["operating_metrics"]
    ]:
        values = benchmark["operating_metrics"][key]
        lines.append(f"| {key} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} |")
    lines += [
        "",
        f"Reference baseline rejected {benchmark.get('reference_rejection_count', 0)} image pairs. Their ground-truth boxes count as unlocalized false negatives; these samples were not dropped. Rejections require review and are reported separately from no-detection escapes.",
    ]
    lines += [
        "",
        "## CPU inference timing",
        "",
        "Model-only timings exclude upload, decoding, annotation and storage. They are device/load-specific.",
        "",
        "| Method | p50 ms | p95 ms | Samples |",
        "|---|---:|---:|---:|",
    ]
    for name, values in benchmark["timing"].items():
        lines.append(f"| {name} | {values['p50_ms']:.1f} | {values['p95_ms']:.1f} | {values['samples']} |")
    lines += [
        "",
        "## Experimental anomaly mode",
        "",
        f"Method: {anomaly['method']}; {anomaly['pairs']} held-out defective/normal pairs.",
        "",
        f"- Image AUROC: {anomaly['image_auroc']:.4f}.",
        f"- Defective-image recall at normal-validation threshold: {anomaly['defective_image_recall']:.4f}.",
        f"- Clean-template false-reject proxy: {anomaly['clean_template_false_reject_rate_proxy']:.4f}.",
        f"- Sampled pixel AUROC using paired-difference proxy masks: {anomaly['sampled_pixel_auroc_paired_difference_proxy']:.4f}.",
        "",
        "This is a normal-PCB feature-bank experiment, not MVTec performance or full PatchCore. Read its limitations before using the threshold for decisions.",
        "",
        "## Limitations",
        "",
    ]
    lines += [
        "- The initial detector's test false alarms informed the addition of normal training examples. Final results are a previously inspected development benchmark, not a new independent holdout; a fresh external dataset is required to establish generalization. The original report is preserved in benchmark_initial.json."
    ]
    if anomaly["image_auroc"] < 0.6:
        lines += [
            "- The anomaly experiment failed to meaningfully discriminate defective from normal PCB images. It is exposed only as an experimental heatmap; its API outcomes always require manual review."
        ]
    lines.extend("- " + value for value in benchmark["limitations"])
    lines += [
        "- Only the stated laptop/native and Docker paths were checked. Colab cells were syntax-checked locally; a hosted GPU session was not run.",
        "- MVTec/transistor data, industrial cameras, real conveyors, actual production data, cloud deployment and ground-truth monitoring are not validated.",
        "- Metrics are not acceptance criteria for an industrial deployment. No detected defect is not a product-quality certificate.",
        "",
        "Machine-readable evidence: `benchmark.json`, `anomaly-benchmark.json`, `live-smoke.json`, `stack-verification.json`, and `test-results.xml` in this folder.",
    ]
    Path("docs/VALIDATION.md").write_text("\n".join(lines) + "\n")
    print("Rendered docs/VALIDATION.md from measured evidence")


if __name__ == "__main__":
    main()
