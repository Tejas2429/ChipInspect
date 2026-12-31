"""Publish the frozen external evaluation without selecting further settings."""

import json
from pathlib import Path

from core.calibration import filter_predictions
from core.dataset import CLASSES
from core.external_data import external_metrics


def main():
    path = Path("docs/external-sealed_test.json")
    report = json.loads(path.read_text())
    diagnostic = json.loads(Path("docs/external-diagnostic.json").read_text())
    assert report["versions"] == diagnostic["versions"]
    assert report["manifest_sha256"] == diagnostic["manifest_sha256"]
    for key, result in report["results"].items():
        profile, name = key.split("/")
        directory = "pcb_before_recall" if name == "previous" else "pcb_external_frozen"
        metadata = json.loads(Path(f"artifacts/models/{directory}/metadata.json").read_text())
        thresholds = metadata.get("class_thresholds", [metadata["confidence_threshold"]] * 6)
        rows = json.loads(Path(f"artifacts/external/sealed_test-{profile}-{name}.json").read_text())
        result["per_class"] = {
            CLASSES[label]: external_metrics(
                [
                    {
                        **row,
                        "truth": [g for g in row["truth"] if g["class_id"] == label],
                        "predictions": [
                            p
                            for p in filter_predictions(row["predictions"], thresholds)
                            if p["class_id"] == label
                        ],
                    }
                    for row in rows
                ]
            )
            for label in range(5)
        }
    path.write_text(json.dumps(report, indent=2))
    lines = [
        "# Fresh external dataset comparison",
        "",
        "The DeepPCB models generalize poorly to DsPCBSD+ AOI photographs. This is a failed transfer check, not evidence of production readiness. The installed detector weights and operating thresholds remain unchanged. Experimental preprocessing is not installed.",
        "",
        "Author data: [DsPCBSD+ v1](https://figshare.com/articles/dataset/DsPCBSD_/24970329), [dataset paper](https://www.nature.com/articles/s41597-024-03656-8). Public author-hosted download and local CPU inference; no paid service used.",
        "",
        "All 10,259 source images were audited against the 3,000 original DeepPCB inspected/template images: no detected exact byte/pixel or conservative perceptual overlap. Internal near-duplicate grouping found 427 edges and groups were kept within partitions. Physical board/acquisition IDs are unavailable; this cannot establish complete board-level independence.",
        "",
        "Deterministic protocol: 256 diagnostic images; 512 sealed final images, containing 521 boxes in five shared classes across 304 images. Settings were selected on diagnostic data before final inference. Remaining annotations are retained as unsupported defects, never treated as verified clean images. No training, verifier fitting, threshold calibration or preprocessing selection used the final set. No external weight fine-tuning was performed.",
        "",
        "| Pipeline | Recall | Precision | TP / FP / FN | False boxes/image | AP50 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, result in report["results"].items():
        m = result["metrics"]
        lines.append(
            f"| {key} | {m['recall']:.2%} | {m['precision']:.2%} | {m['tp']} / {m['fp']} / {m['fn']} | {m['false_boxes_per_image']:.3f} | {result['average_precision']['map50']:.2%} |"
        )
    lines.extend(
        [
            "",
            "Metrics are class-aware defect-box matches at IoU 0.5, using unchanged original operating thresholds. AP uses ranked proposals at a shared 0.05 floor and the project's 101-point evaluator. CPU timings include warmup and concurrent local validation activity; no speed comparison is claimed.",
            "",
            "**Clean-image false-alarm rate is unavailable:** this collection contains zero verified clean images. False boxes per defective image are a separate measurement. Pinhole predictions are reported separately and excluded from shared-class scoring.",
            "",
            "Taxonomy: SH=short, SP=spur, SC=spurious_copper, OP=open, MB=mousebite. HB (hole breakout) is not pin_hole. HB, CS, CFO and BMFO are outside this model's taxonomy. Scores cover five shared semantic classes, whose annotation conventions may also differ between sources.",
            "",
            "The diagnostic winner was inverted Otsu binarization at native resolution. Enlarging to 640 was also tried on diagnostic data and rejected. Preprocessing remains an offline experiment because diagnostic recall was below 80%; that minimum is only an experiment rejection rule, not a production acceptance criterion. Final results did not choose or tune the pipeline.",
            "",
            "Fixes: external evaluation uses explicit source cleanliness rather than empty mapped labels; unsupported classes cannot masquerade as clean negatives. YOLO inspections now require review when dimensions differ from 640 x 640 or fewer than 85% of sampled pixels have near-binary tones. Existing color/contrast checks also remain. These checks are conservative heuristics, not a reliable general OOD detector; resizing/binarizing an unsupported photo can evade them. The live API was checked on color and grayscale diagnostic photographs. Original 1,000-image benchmark inputs were audited for new guard warnings.",
            "",
            "Remaining model-quality issue: real AOI images need source-specific training and evaluation, including verified clean boards and acquisition-separated holdouts. The external adaptation partition is reserved for that follow-up. Do not use current outputs to accept or reject factory products automatically.",
            "",
            "Reproduction: `python -m scripts.fetch_external`, `python -m scripts.prepare_external`, `python -m scripts.evaluate_external --profiles raw binary binary640`, `python -m scripts.evaluate_external --split sealed_test --profiles raw binary`, `python -m scripts.report_external`. Original frozen model bundles are required. Preparation/evaluation refuse to overwrite existing manifests/reports. Audit hashes and counts: `external-protocol.json`; frozen evaluation plans: `external-diagnostic.plan.json` and `external-sealed_test.plan.json`; per-class results: `external-sealed_test.json`; raw predictions and source manifest remain in ignored local artifacts/data. A rerun is a reproduction, not a newly untouched holdout.",
            "",
            "Licensing: public author research download. The downloaded Figshare API license object and COCO license fields were unset, while secondary catalogs advertise CC BY 4.0. Preserve provenance and do not infer commercial redistribution rights from free access; external images are not bundled or published.",
        ]
    )
    Path("docs/external-comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
