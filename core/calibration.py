"""Joint per-class operating points with an image-level normal false-alarm budget."""

import numpy as np

from core.evaluation import match, summarize

GRID = [
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.925,
    0.95,
    0.975,
    0.99,
    1.0,
]


def filter_predictions(predictions, thresholds):
    return [p for p in predictions if p["confidence"] >= thresholds[p["class_id"]]]


def operating_metrics(rows, thresholds):
    totals = dict(tp=0, fp=0, fn=0)
    normal, false_alarms, defective, escapes = 0, 0, 0, 0
    for row in rows:
        selected = filter_predictions(row["predictions"], thresholds)
        counts = match(selected, row["truth"])
        for key in totals:
            totals[key] += counts[key]
        if row["truth"]:
            defective += 1
            escapes += not selected
        else:
            normal += 1
            false_alarms += bool(selected)
    return {
        **summarize(totals),
        "normal_images": normal,
        "normal_false_reject_rate": false_alarms / max(1, normal),
        "defective_image_escape_rate": escapes / max(1, defective),
    }


def calibrate_classes(rows, max_normal_fpr=0.05, classes=6, min_precision=0):
    if not rows or not 0 <= max_normal_fpr <= 1 or not 0 <= min_precision <= 1:
        raise ValueError("Supply validation rows and a false-alarm target between zero and one")
    normal_rows = [r for r in rows if not r["truth"]]
    if not normal_rows:
        raise ValueError("Normal validation images are required")
    counts = np.zeros((classes, len(GRID), 3), dtype=int)
    flags = np.zeros((classes, len(GRID), len(normal_rows)), dtype=bool)
    for label in range(classes):
        for t_index, threshold in enumerate(GRID):
            normal_index = 0
            for row in rows:
                predicted = [
                    p for p in row["predictions"] if p["class_id"] == label and p["confidence"] >= threshold
                ]
                truth = [g for g in row["truth"] if g["class_id"] == label]
                matched = match(predicted, truth)
                counts[label, t_index] += [matched[k] for k in ["tp", "fp", "fn"]]
                if not row["truth"]:
                    flags[label, t_index, normal_index] = bool(predicted)
                    normal_index += 1

    def score(indices):
        n = counts[np.arange(classes), indices].sum(axis=0)
        metric = summarize(dict(zip(["tp", "fp", "fn"], (int(x) for x in n), strict=True)))
        fpr = float(flags[np.arange(classes), indices].any(axis=0).mean())
        feasible = fpr <= max_normal_fpr and (metric["precision"] >= min_precision or n[0] + n[1] == 0)
        return (metric["f2"], metric["recall"], metric["precision"]) if feasible else (-1, -1, -1)

    solutions = []
    for start in [0.8, 0.9, 0.95, 1.0]:
        indices = np.full(classes, GRID.index(start), dtype=int)
        if score(indices)[0] < 0:
            continue
        for _ in range(40):
            best_score, best_indices = score(indices), indices.copy()
            for label in range(classes):
                for choice in range(len(GRID)):
                    trial = indices.copy()
                    trial[label] = choice
                    trial_score = score(trial)
                    if trial_score > best_score:
                        best_score, best_indices = trial_score, trial
            if np.array_equal(indices, best_indices):
                break
            indices = best_indices
        solutions.append((score(indices), [GRID[int(i)] for i in indices]))
    if not solutions:
        raise ValueError("No feasible class thresholds at the requested normal false-alarm budget")
    _, thresholds = max(solutions)
    return thresholds, operating_metrics(rows, thresholds)
