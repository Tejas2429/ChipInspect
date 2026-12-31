"""Evaluate a fitted PCB-normal patch bank. Pixel masks are paired-difference PROXIES."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from core.anomaly import PatchBank
from core.images import decode_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/models/anomaly"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", type=Path, default=Path("docs/anomaly-benchmark.json"))
    args = parser.parse_args()
    model = PatchBank.load(args.model)
    import torch

    torch.set_num_threads(1)
    manifest = json.loads(Path("data/pcb/manifest.json").read_text())
    entries = manifest["splits"][args.split]
    scores, labels, pixel_scores, pixel_labels = [], [], [], []
    normal_flags = defective_flags = 0
    rng = np.random.default_rng(42)
    for index, entry in enumerate(entries):
        image = decode_image(Path(entry["image"]).read_bytes())
        normal = decode_image(Path(entry["template"]).read_bytes())
        defective_score, heatmap, _ = model.predict(image)
        normal_score, _, _ = model.predict(normal)
        labels.extend([1, 0])
        scores.extend([defective_score, normal_score])
        normal_flags += normal_score > model.threshold
        defective_flags += defective_score > model.threshold
        # The returned heatmap is clipped for visualization. Recover per-patch distances for evaluation.
        distances = model.distances(model.features(image)).reshape(28, 28)
        resized = cv2.resize(distances, (image.shape[1], image.shape[0])).reshape(-1)
        mask = (
            cv2.absdiff(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.cvtColor(normal, cv2.COLOR_RGB2GRAY))
            >= 32
        ).reshape(-1)
        sample = rng.choice(len(mask), min(2048, len(mask)), replace=False)
        pixel_scores.extend(resized[sample].tolist())
        pixel_labels.extend(mask[sample].tolist())
        if index % 50 == 0:
            print(f"Anomaly evaluation {index + 1}/{len(entries)}", flush=True)
    report = {
        "method": "ResNet18 layer2 random patch bank",
        "split": args.split,
        "pairs": len(entries),
        "image_auroc": float(roc_auc_score(labels, scores)),
        "sampled_pixel_auroc_paired_difference_proxy": float(roc_auc_score(pixel_labels, pixel_scores)),
        "defective_image_recall": defective_flags / len(entries),
        "clean_template_false_reject_rate_proxy": normal_flags / len(entries),
        "threshold": model.threshold,
        "pixel_samples": len(pixel_scores),
        "limitations": [
            "PCB normal templates, not an MVTec/transistor benchmark.",
            "Pixel labels are derived from aligned reference differences, not official segmentation masks.",
            "Normal templates are curated proxies and source-board overlap may remain.",
            "Threshold selected on normal validation examples only; random patch bank is not full PatchCore.",
        ],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
