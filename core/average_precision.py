"""101-point confidence-ranked AP for plain boxes; no crowd/ignore annotations."""

import numpy as np

from core.evaluation import iou


def average_precision(rows, classes=6):
    scores = []
    per_class = {}
    for label in range(classes):
        truth = [[g["box"] for g in row["truth"] if g["class_id"] == label] for row in rows]
        count = sum(len(g) for g in truth)
        if not count:
            continue
        ranked = sorted(
            [
                (p["confidence"], index, p["box"])
                for index, row in enumerate(rows)
                for p in row["predictions"]
                if p["class_id"] == label
            ],
            key=lambda p: -p[0],
        )
        aps = []
        for cutoff in np.linspace(0.5, 0.95, 10):
            used = [set() for _ in rows]
            hits = []
            for _, index, box in ranked:
                best = max(
                    [(iou(box, g), k) for k, g in enumerate(truth[index]) if k not in used[index]],
                    default=(0, -1),
                )
                hit = best[0] >= cutoff
                hits.append(hit)
                if hit:
                    used[index].add(best[1])
            tp = np.cumsum(hits, dtype=float)
            precision = tp / np.maximum(1, np.arange(1, len(hits) + 1))
            recall = tp / count
            aps.append(
                float(np.mean([precision[recall >= r].max(initial=0) for r in np.linspace(0, 1, 101)]))
            )
        per_class[str(label)] = {"ap50": aps[0], "ap50_95": float(np.mean(aps))}
        scores.append(aps)
    return {
        "map50": float(np.mean([r[0] for r in scores])) if scores else 0,
        "map50_95": float(np.mean(scores)) if scores else 0,
        "per_class": per_class,
        "method": "101-point interpolated AP, confidence-ranked greedy box matching, IoU 0.50:0.05:0.95, shared detector proposal floor 0.05, max 300 proposals/image; not the previous Ultralytics evaluator",
    }
