"""Paired single-image-input comparison. Never chooses settings using test outcomes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from core.average_precision import average_precision
from core.calibration import filter_predictions, operating_metrics
from core.evaluation import labels_to_boxes, latency_summary, match, summarize
from core.images import annotate, decode_image
from core.inference import YoloDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, default=Path("artifacts/models/pcb_before_recall"))
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/pcb_with_normals"))
    p.add_argument("--output", type=Path, default=Path("docs/recall-comparison.json"))
    a = p.parse_args()
    models = {"current": YoloDetector(a.baseline), "candidate": YoloDetector(a.candidate)}
    images = sorted((a.data / "images/test").glob("*.jpg"))
    rows, timings = {k: [] for k in models}, {k: [] for k in models}
    sample = decode_image(images[0].read_bytes())
    for model in models.values():
        model.predict(sample, raw=True)
    cases = []
    gallery = Path("artifacts/recall-comparison")
    gallery.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(images):
        content = path.read_bytes()
        image = decode_image(content)
        truth = labels_to_boxes(a.data / "labels/test" / (path.stem + ".txt"), image.shape[1], image.shape[0])
        item = {"id": path.stem, "sha256": hashlib.sha256(content).hexdigest(), "normal": not truth}
        predictions = {}
        for name, model in models.items():
            start = time.perf_counter()
            raw = model.predict(image, raw=True)
            timings[name].append((time.perf_counter() - start) * 1000)
            rows[name].append({"id": path.stem, "truth": truth, "predictions": raw})
            predictions[name] = filter_predictions(raw, model.class_thresholds)
            item[name] = {**match(predictions[name], truth), "flagged": bool(predictions[name])}
        cases.append(item)
        if len(list(gallery.glob("*-current.png"))) < 6 and (
            item["current"]["fn"] != item["candidate"]["fn"]
            or item["current"]["flagged"] != item["candidate"]["flagged"]
        ):
            for name in models:
                (gallery / f"{path.stem}-{name}.png").write_bytes(annotate(image, predictions[name]))
        if index % 100 == 0:
            print(f"Compared {index + 1}/{len(images)}", flush=True)
    report = {
        "images": len(images),
        "normal_images": sum(c["normal"] for c in cases),
        "same_inputs": "Both methods receive the same single image, no clean reference at inference",
        "status": "Previously inspected development benchmark; candidate selected using validation only. No independent generalization claim.",
        "models": {},
        "cases": cases,
    }
    for name, model in models.items():
        by_class = {}
        for label, class_name in enumerate(model.metadata["classes"]):
            totals = dict(tp=0, fp=0, fn=0)
            for row in rows[name]:
                pred = [
                    r
                    for r in filter_predictions(row["predictions"], model.class_thresholds)
                    if r["class_id"] == label
                ]
                truth = [r for r in row["truth"] if r["class_id"] == label]
                for key, value in match(pred, truth).items():
                    totals[key] += value
            by_class[class_name] = summarize(totals)
        report["models"][name] = {
            "version": model.version,
            "metadata": model.metadata,
            "operating_metrics": operating_metrics(rows[name], model.class_thresholds),
            "average_precision": average_precision(rows[name]),
            "per_class": by_class,
            "latency": latency_summary(timings[name]),
        }
    old, new = (report["models"][n]["operating_metrics"] for n in ["current", "candidate"])
    report["changes"] = {
        "recall_pp": 100 * (new["recall"] - old["recall"]),
        "false_alarm_pp": 100 * (new["normal_false_reject_rate"] - old["normal_false_reject_rate"]),
        "precision_pp": 100 * (new["precision"] - old["precision"]),
        "clean_false_alarms_removed": sum(
            c["normal"] and c["current"]["flagged"] and not c["candidate"]["flagged"] for c in cases
        ),
        "clean_false_alarms_added": sum(
            c["normal"] and not c["current"]["flagged"] and c["candidate"]["flagged"] for c in cases
        ),
    }
    a.output.write_text(json.dumps(report, indent=2))
    lines = [
        "# Recall and false-alarm comparison",
        "",
        report["status"],
        "",
        report["same_inputs"],
        "",
        "| Metric | Previous | Candidate |",
        "|---|---:|---:|",
    ]
    for key in ["recall", "precision", "f1", "f2", "normal_false_reject_rate", "defective_image_escape_rate"]:
        lines.append(f"| {key} | {old[key]:.4f} | {new[key]:.4f} |")
    for key in ["map50", "map50_95"]:
        lines.append(
            f"| 101-point {key} | {report['models']['current']['average_precision'][key]:.4f} | {report['models']['candidate']['average_precision'][key]:.4f} |"
        )
    lines += [
        "",
        report["models"]["candidate"]["average_precision"]["method"],
        "",
        "Timing includes detector proposals and optional verifier at a common proposal floor; excludes image decode, annotation, persistence and HTTP. One warmup per method. CPU load and device affect timings.",
        "",
        "The clean images are curated templates, not production clean boards. Source-board overlap, group correlation and repeated benchmark inspection limit generalization claims. No test thresholds were searched.",
        "",
        "Full per-image outcomes, source hashes, per-class metrics and latency: `recall-comparison.json`. Six paired example overlays: `artifacts/recall-comparison`.",
    ]
    a.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"changes": report["changes"], "current": old, "candidate": new}, indent=2))


if __name__ == "__main__":
    main()
