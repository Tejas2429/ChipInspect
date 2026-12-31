"""Evaluate a frozen detector and preserve each dataset's explicit benchmark status."""

import argparse
import json
import platform
import time
from collections import Counter
from pathlib import Path

import psutil

from core.average_precision import average_precision
from core.calibration import filter_predictions
from core.evaluation import labels_to_boxes, latency_summary, match, summarize
from core.images import annotate, decode_image
from core.inference import ReferenceDetector, YoloDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/pcb"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/models/pcb"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark.json"))
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    entries = manifest["splits"][args.split]
    detector = None if args.reference_only else YoloDetector(args.model)
    baseline = ReferenceDetector()
    counters = {
        k: Counter(tp=0, fp=0, fn=0)
        for k in ["yolo_class_aware", "yolo_localization", "reference_localization"]
    }
    per_class = {name: Counter(tp=0, fp=0, fn=0) for name in manifest["classes"]}
    times = {"yolo": [], "reference": []}
    clean_flags, escapes = {"yolo": 0, "reference": 0}, {"yolo": 0, "reference": 0}
    examples = []
    raw_rows = []
    reference_rejections = []
    if detector:
        detector.predict(decode_image(Path(entries[0]["image"]).read_bytes()))
    for index, entry in enumerate(entries):
        image = decode_image(Path(entry["image"]).read_bytes())
        reference = decode_image(Path(entry["template"]).read_bytes())
        truth = labels_to_boxes(
            args.data / "labels" / args.split / (entry["id"] + ".txt"), image.shape[1], image.shape[0]
        )
        started = time.perf_counter()
        reference_rejected = False
        try:
            base_predictions = baseline.predict(image, reference)
        except ValueError as exc:
            reference_rejected = True
            base_predictions = []
            reference_rejections.append({"id": entry["id"], "reason": str(exc)})
        times["reference"].append((time.perf_counter() - started) * 1000)
        counters["reference_localization"].update(match(base_predictions, truth, class_aware=False))
        clean_flags["reference"] += bool(baseline.predict(reference, reference))
        escapes["reference"] += not base_predictions and not reference_rejected
        if detector:
            started = time.perf_counter()
            if detector.verifier is not None:
                raw = detector.predict(image, raw=True)
                raw_rows.append({"truth": truth, "predictions": raw})
                predictions = filter_predictions(raw, detector.class_thresholds)
            else:
                predictions = detector.predict(image)
            times["yolo"].append((time.perf_counter() - started) * 1000)
            counts = match(predictions, truth)
            counters["yolo_class_aware"].update(counts)
            counters["yolo_localization"].update(match(predictions, truth, class_aware=False))
            for label, name in enumerate(manifest["classes"]):
                per_class[name].update(
                    match(
                        [p for p in predictions if p["class_id"] == label],
                        [g for g in truth if g["class_id"] == label],
                    )
                )
            if detector.verifier is not None:
                clean_raw = detector.predict(reference, raw=True)
                if manifest.get("normal_images"):
                    raw_rows.append({"truth": [], "predictions": clean_raw})
                clean_predictions = filter_predictions(clean_raw, detector.class_thresholds)
            else:
                clean_predictions = detector.predict(reference)
            clean_flags["yolo"] += bool(clean_predictions)
            if manifest.get("normal_images"):
                counters["yolo_class_aware"].update(match(clean_predictions, []))
                counters["yolo_localization"].update(match(clean_predictions, [], class_aware=False))
                for label, name in enumerate(manifest["classes"]):
                    per_class[name].update(
                        match([p for p in clean_predictions if p["class_id"] == label], [])
                    )
            escapes["yolo"] += not predictions
            if counts["fn"] or counts["fp"]:
                example = {"id": entry["id"], **counts}
                if len(examples) < 6:
                    gallery = Path("artifacts/failure-gallery") / args.split
                    gallery.mkdir(parents=True, exist_ok=True)
                    prediction_path = gallery / f"{entry['id']}-predictions.png"
                    truth_path = gallery / f"{entry['id']}-ground-truth.png"
                    prediction_path.write_bytes(annotate(image, predictions))
                    truth_detections = [
                        {**gt, "class_name": manifest["classes"][gt["class_id"]]} for gt in truth
                    ]
                    truth_path.write_bytes(annotate(image, truth_detections))
                    example.update(
                        {"prediction_image": str(prediction_path), "ground_truth_image": str(truth_path)}
                    )
                examples.append(example)
        if index % 50 == 0:
            print(f"Evaluated {index + 1}/{len(entries)}", flush=True)
    report = {
        "split": args.split,
        "images": len(entries),
        "normal_images_evaluated": len(entries) if manifest.get("normal_images") else 0,
        "evaluation_status": manifest.get("evaluation_status", "Original official held-out test benchmark"),
        "iou": 0.5,
        "operating_metrics": {
            k: summarize(v) for k, v in counters.items() if detector or k.startswith("reference")
        },
        "per_class": {k: summarize(v) for k, v in per_class.items()} if detector else {},
        "reference_rejection_count": len(reference_rejections),
        "reference_rejection_rate": len(reference_rejections) / len(entries),
        "reference_rejections": reference_rejections,
        "timing": {k: latency_summary(v) for k, v in times.items() if v},
        "timing_protocol": {
            "batch_size": 1,
            "yolo_warmup_images_excluded": 1 if detector else 0,
            "torch_threads": 4,
            "excludes": ["decode", "annotation", "storage", "HTTP"],
        },
        "clean_reference_false_reject_proxy": {
            k: v / len(entries) for k, v in clean_flags.items() if detector or k == "reference"
        },
        "defective_image_escape_rate": {
            k: v / len(entries) for k, v in escapes.items() if detector or k == "reference"
        },
        "device": platform.processor(),
        "ram_rss_mb": psutil.Process().memory_info().rss / 1024**2,
        "failed_examples": examples[:30],
        "model_metadata": detector.metadata if detector else None,
        "limitations": [
            manifest["limitations"],
            "Clean templates are curated proxies, not a production clean-board set.",
            "Reference baseline receives an aligned reference; YOLO receives one image.",
            "Reference identical-image false-alarm proxy is trivial and should not imply real robustness.",
            "Rejected reference comparisons count as unlocalized ground-truth boxes (false negatives), not excluded samples; rejection rate is separate from no-detection escape rate.",
            "Inference timing excludes upload, image decode, annotation and storage.",
        ],
    }
    if detector and detector.verifier is not None:
        ap = average_precision(raw_rows)
        report["standard_detection_metrics"] = {"map50": ap["map50"], "map50_95": ap["map50_95"]}
        report["ap_method"] = ap["method"]
    elif detector:
        from ultralytics import YOLO

        results = YOLO(str(args.model / "best.pt")).val(
            data=str((args.data / "data.yaml").resolve()),
            split=args.split,
            imgsz=detector.imgsz,
            device="cpu",
            workers=0,
            batch=8,
            plots=True,
            project=str(Path("runs/evaluation").resolve()),
            name=args.split,
            verbose=False,
        )
        report["standard_detection_metrics"] = {
            "map50": float(results.box.map50),
            "map50_95": float(results.box.map),
            "per_class_map50_95": dict(
                zip(manifest["classes"], [float(x) for x in results.box.maps], strict=True)
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"failed_examples", "model_metadata"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
