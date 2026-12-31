import numpy as np


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match(predictions, truth, threshold=0.5, class_aware=True):
    used, tp = set(), 0
    for prediction in sorted(predictions, key=lambda p: p.get("confidence") or 0, reverse=True):
        candidates = [
            (iou(prediction["box"], gt["box"]), index)
            for index, gt in enumerate(truth)
            if index not in used and (not class_aware or prediction["class_id"] == gt["class_id"])
        ]
        best = max(candidates, default=(0, -1))
        if best[0] >= threshold:
            used.add(best[1])
            tp += 1
    return {"tp": tp, "fp": len(predictions) - tp, "fn": len(truth) - tp}


def summarize(counts):
    tp, fp, fn = (counts[k] for k in ["tp", "fp", "fn"])
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {
        **counts,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "f2": 5 * precision * recall / max(1e-12, 4 * precision + recall),
    }


def labels_to_boxes(path, width, height):
    rows = []
    for row in path.read_text().splitlines():
        label, cx, cy, w, h = map(float, row.split())
        rows.append(
            {
                "class_id": int(label),
                "box": [
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                ],
            }
        )
    return rows


def latency_summary(values):
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(np.mean(values)),
        "samples": len(values),
    }


def select_operating_threshold(results, normal_images, max_normal_fpr):
    if not 0 <= max_normal_fpr <= 1:
        raise ValueError("Normal false-reject target must be between zero and one")
    thresholds = [float(value) for value in results]
    eligible = [
        t
        for t in thresholds
        if not normal_images or results[str(t)]["normal_false_reject_rate"] <= max_normal_fpr
    ]
    target_met = bool(eligible)
    if not eligible:
        lowest_fpr = min(results[str(t)]["normal_false_reject_rate"] for t in thresholds)
        eligible = [t for t in thresholds if results[str(t)]["normal_false_reject_rate"] == lowest_fpr]
    best = max(eligible, key=lambda t: (results[str(t)]["f2"], results[str(t)]["precision"]))
    return best, target_met
