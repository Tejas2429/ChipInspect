"""Freeze AOI operating point using validation only; never opens final images."""

import hashlib
import json
import shutil
from pathlib import Path

from core.calibration import filter_predictions
from core.dataset import CLASSES
from core.external_data import external_metrics
from core.images import decode_image
from core.inference import YoloDetector


def metrics(rows, threshold):
    selected = [
        {**r, "predictions": filter_predictions(r["predictions"], [threshold] * 5 + [1.0])} for r in rows
    ]
    full = [r for r in selected if r["kind"] == "full"]
    proxy = [r for r in selected if r["kind"] == "roi_proxy"]
    return {
        **external_metrics(full),
        "roi_proxy_images": len(proxy),
        "roi_proxy_flag_rate": sum(bool(r["predictions"]) for r in proxy) / max(1, len(proxy)),
    }


def select_threshold(sweep):
    feasible = {
        t: m
        for t, m in sweep.items()
        if m["precision"] >= 0.75 and m["false_boxes_per_image"] <= 0.10 and m["roi_proxy_flag_rate"] <= 0.05
    }
    if feasible:
        return max(feasible, key=lambda t: (feasible[t]["recall"], feasible[t]["f2"])), True
    return min(
        sweep,
        key=lambda t: (
            max(0, 0.75 - sweep[t]["precision"])
            + max(0, sweep[t]["false_boxes_per_image"] - 0.1)
            + max(0, sweep[t]["roi_proxy_flag_rate"] - 0.05),
            -sweep[t]["f2"],
        ),
    ), False


def main():
    directory = Path("artifacts/models/aoi")
    if (directory / "metadata.json").exists():
        raise RuntimeError("Do not overwrite a frozen candidate")
    directory.mkdir(parents=True, exist_ok=True)
    weights = Path("runs/aoi_rgb_cpu/weights/best.pt")
    shutil.copy2(weights, directory / "best.pt")
    source = Path("data/aoi/manifest.json")
    manifest = json.loads(source.read_text())
    metadata = {
        "classes": CLASSES,
        "trained_for_pcb": True,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "confidence_threshold": 0.5,
        "class_thresholds": [0.5] * 5 + [1.0],
        "imgsz": 320,
        "supported_class_ids": list(range(5)),
        "input_domain": "dspcbsd-aoi-rgb",
        "dataset_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_checkpoint": str(weights),
        "initialization_sha256": hashlib.sha256(
            Path("artifacts/models/pcb_external_frozen/best.pt").read_bytes()
        ).hexdigest(),
        "training_args_sha256": hashlib.sha256(Path("runs/aoi_rgb_cpu/args.yaml").read_bytes()).hexdigest(),
        "training_history_sha256": hashlib.sha256(
            Path("runs/aoi_rgb_cpu/results.csv").read_bytes()
        ).hexdigest(),
        "limitations": "Five common PCB classes only. No pin-hole training; four native AOI defect types unsupported. Annotation-free ROI proxies are not verified clean boards. Manual review required.",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
    model = YoloDetector(directory)
    rows = []
    for index, row in enumerate(manifest["splits"]["val"]):
        data = Path(row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Validation input changed")
        rows.append({**row, "predictions": model.predict(decode_image(data), raw=True)})
        if index % 128 == 0:
            print(f"Validation {index}/{len(manifest['splits']['val'])}", flush=True)
    sweep = {str(t / 100): metrics(rows, t / 100) for t in [*range(5, 100, 5), 97.5, 99, 100]}
    threshold, feasible = select_threshold(sweep)
    metadata.update(
        {
            "confidence_threshold": min(float(threshold), 0.99),
            "class_thresholds": [float(threshold)] * 5 + [1.0],
            "operating_metrics": sweep[threshold],
            "selection_constraints_met": feasible,
            "selection": manifest["protocol"],
            "validation_sweep": sweep,
        }
    )
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
    Path("artifacts/aoi").mkdir(parents=True, exist_ok=True)
    Path("artifacts/aoi/validation-predictions.json").write_text(json.dumps(rows))
    Path("docs/aoi-validation-selection.json").write_text(json.dumps(metadata, indent=2))
    print(
        json.dumps(
            {"threshold": threshold, "constraints_met": feasible, "metrics": sweep[threshold]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
