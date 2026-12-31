"""Frozen external-data comparison; preprocessing experiments are diagnostic only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2

from core.average_precision import average_precision
from core.calibration import filter_predictions
from core.evaluation import latency_summary
from core.external_data import external_metrics
from core.images import decode_image
from core.inference import YoloDetector


def prepare(image, profile):
    if profile == "raw":
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if profile == "binary640":
        binary = cv2.resize(binary, (640, 640), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["diagnostic", "sealed_test"], default="diagnostic")
    parser.add_argument("--profiles", nargs="+", choices=["raw", "binary", "binary640"], default=["raw"])
    args = parser.parse_args()
    source = Path("data/external/dspcbsd/manifest.json")
    manifest = json.loads(source.read_text())
    destination = Path(f"docs/external-{args.split}.json")
    if destination.exists():
        raise RuntimeError("Existing evaluation must not be overwritten")
    models = {
        "previous": YoloDetector(Path("artifacts/models/pcb_before_recall")),
        "improved": YoloDetector(Path("artifacts/models/pcb_external_frozen")),
    }
    selection = None
    if args.split == "sealed_test":
        diagnostic = json.loads(Path("docs/external-diagnostic.json").read_text())
        candidates = {
            key: value["metrics"] for key, value in diagnostic["results"].items() if key.endswith("/improved")
        }
        winner = max(candidates, key=lambda key: candidates[key]["f2"])
        expected = ["raw"] if winner == "raw/improved" else ["raw", winner.split("/")[0]]
        if args.profiles != expected:
            raise ValueError(f"Sealed test profiles must match diagnostic choice: {expected}")
        selection = {
            "winner": winner,
            "diagnostic_metrics": candidates[winner],
            "deployment": "Diagnostic recall below 0.8: do not install experimental preprocessing; retain review-required input guard. Final test is reporting only.",
        }
    plan = {
        "split": args.split,
        "profiles": args.profiles,
        "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "versions": {key: model.version for key, model in models.items()},
        "diagnostic_selection": selection,
        "selection_rule": "Diagnostic-only: largest F2 among preprocessing variants; deploy only if precision and recall both exceed raw improved. No thresholds or weights changed.",
    }
    destination.with_suffix(".plan.json").write_text(json.dumps(plan, indent=2))
    report = {**plan, "results": {}}
    records = manifest["selected"][args.split]
    for profile in args.profiles:
        for name, model in models.items():
            rows, times = [], []
            for index, record in enumerate(records):
                data = Path(record["path"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise RuntimeError("External input changed")
                image = decode_image(data)
                prepared = prepare(image, profile)
                start = time.perf_counter()
                predictions = model.predict(prepared, raw=True)
                times.append((time.perf_counter() - start) * 1000)
                for p in predictions:
                    p["box"] = [
                        v * image.shape[1 if k % 2 == 0 else 0] / prepared.shape[1 if k % 2 == 0 else 0]
                        for k, v in enumerate(p["box"])
                    ]
                rows.append({**record, "predictions": predictions})
                if index % 128 == 0:
                    print(f"{profile}/{name}: {index}/{len(records)}", flush=True)
            metrics = external_metrics(
                [
                    {**row, "predictions": filter_predictions(row["predictions"], model.class_thresholds)}
                    for row in rows
                ]
            )
            report["results"][f"{profile}/{name}"] = {
                "metrics": metrics,
                "average_precision": average_precision(rows, classes=5),
                "latency": latency_summary(times),
            }
            cache = Path(f"artifacts/external/{args.split}-{profile}-{name}.json")
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rows))
            print(json.dumps({"pipeline": f"{profile}/{name}", **metrics}), flush=True)
    destination.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
