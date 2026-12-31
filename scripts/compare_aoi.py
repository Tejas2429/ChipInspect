"""Open the fresh AOI holdout only after training and operating point are frozen."""

import hashlib
import json
import time
from pathlib import Path

from core.average_precision import average_precision
from core.calibration import filter_predictions
from core.evaluation import latency_summary
from core.external_data import external_metrics
from core.images import annotate, decode_image
from core.inference import YoloDetector
from scripts.evaluate_external import prepare


def main():
    output = Path("docs/aoi-fresh-comparison.json")
    if output.exists():
        raise RuntimeError("Do not overwrite a completed fresh evaluation")
    manifest_path = Path("data/aoi/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    candidate_metadata = Path("artifacts/models/aoi/metadata.json")
    selected = json.loads(candidate_metadata.read_text())
    if not selected.get("validation_sweep"):
        raise ValueError("Freeze validation operating point first")
    models = {
        "current_raw": (YoloDetector(Path("artifacts/models/pcb_external_frozen")), "raw"),
        "current_binarized": (YoloDetector(Path("artifacts/models/pcb_external_frozen")), "binary"),
        "aoi_trained": (YoloDetector(Path("artifacts/models/aoi")), "raw"),
    }
    plan = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "candidate_metadata_sha256": hashlib.sha256(candidate_metadata.read_bytes()).hexdigest(),
        "versions": {k: m.version for k, (m, _) in models.items()},
        "freshness": manifest["freshness"],
        "negative_scope": manifest["negative_scope"],
        "validation_constraints_met": selected["selection_constraints_met"],
    }
    Path("docs/aoi-fresh-comparison.plan.json").write_text(json.dumps(plan, indent=2))
    report = {**plan, "results": {}}
    gallery = Path("artifacts/aoi/examples")
    gallery.mkdir(parents=True, exist_ok=True)
    for name, (model, profile) in models.items():
        rows, times = [], []
        for index, record in enumerate(manifest["splits"]["test"]):
            data = Path(record["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Fresh input changed")
            image = decode_image(data)
            start = time.perf_counter()
            raw = model.predict(prepare(image, profile), raw=True)
            times.append((time.perf_counter() - start) * 1000)
            predictions = [p for p in filter_predictions(raw, model.class_thresholds) if p["class_id"] < 5]
            rows.append({**record, "predictions": predictions, "raw_predictions": raw})
            if record["kind"] == "full" and index < 12:
                (gallery / f"{index:03d}-{name}.png").write_bytes(annotate(image, predictions))
            if index % 128 == 0:
                print(f"{name}: {index}/{len(manifest['splits']['test'])}", flush=True)
        full = [r for r in rows if r["kind"] == "full"]
        proxies = [r for r in rows if r["kind"] == "roi_proxy"]
        report["results"][name] = {
            "metrics": external_metrics(full),
            "roi_proxy_images": len(proxies),
            "roi_proxy_false_flags": sum(bool(r["predictions"]) for r in proxies),
            "roi_proxy_flag_rate": sum(bool(r["predictions"]) for r in proxies) / max(1, len(proxies)),
            "average_precision": average_precision(
                [{**r, "predictions": r["raw_predictions"]} for r in full], classes=5
            ),
            "per_class": {
                str(label): external_metrics(
                    [
                        {
                            **r,
                            "truth": [g for g in r["truth"] if g["class_id"] == label],
                            "predictions": [p for p in r["predictions"] if p["class_id"] == label],
                        }
                        for r in full
                    ]
                )
                for label in range(5)
            },
            "latency": latency_summary(times),
        }
        Path(f"artifacts/aoi/fresh-{name}.json").write_text(json.dumps(rows))
        print(
            json.dumps(
                {
                    "pipeline": name,
                    **report["results"][name]["metrics"],
                    "roi_proxy_flag_rate": report["results"][name]["roi_proxy_flag_rate"],
                }
            ),
            flush=True,
        )
    output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
