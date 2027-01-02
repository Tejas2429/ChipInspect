"""AOI-specific threshold search with explicit false-box/image/proxy constraints."""

import math

from core.calibration import filter_predictions
from core.evaluation import match
from core.external_data import external_metrics

GRID = [i / 1000 for i in range(50, 1000, 25)] + [0.99, 1.0]


def measured(rows, thresholds):
    selected = [{**r, "predictions": filter_predictions(r["predictions"], thresholds)} for r in rows]
    full = [r for r in selected if r["kind"] == "full"]
    proxies = [r for r in selected if r["kind"] == "roi_proxy"]
    return {
        **external_metrics(full),
        "fp_flagged_full_images": sum(match(r["predictions"], r["truth"])["fp"] > 0 for r in full),
        "roi_proxy_images": len(proxies),
        "roi_proxy_flags": sum(bool(r["predictions"]) for r in proxies),
        "roi_proxy_flag_rate": sum(bool(r["predictions"]) for r in proxies) / max(1, len(proxies)),
    }


def search(
    rows,
    reference,
    *,
    buffered=True,
    width=12,
    factor=None,
    clean_rows=(),
    clean_budget=0,
    grid=None,
    clean_box_budget=None,
    protected_clean_rows=(),
):
    grid = GRID if grid is None else sorted(set(grid))
    if not grid or any(
        not isinstance(t, (float, int)) or not math.isfinite(t) or not 0 < t <= 1 for t in grid
    ):
        raise ValueError("Threshold grid must contain finite values in (0, 1]")
    box_budget = math.floor(reference["fp"] * (factor if factor is not None else 0.8 if buffered else 1))
    image_budget = math.floor(
        reference["fp_flagged_full_images"] * (factor if factor is not None else 0.85 if buffered else 1)
    )
    # State: TP, FP, bitset of false-flagged full images, ROI bitset, thresholds.
    states = [(0, 0, 0, 0, [], 0, 0)]
    for label in range(5):
        curves = []
        for threshold in grid:
            if any(
                any(p["class_id"] == label and p["confidence"] >= threshold for p in row["predictions"])
                for row in protected_clean_rows
            ):
                continue
            tp, fp, image_bits, proxy_bits = 0, 0, 0, 0
            for index, row in enumerate(rows):
                pred = [
                    p for p in row["predictions"] if p["class_id"] == label and p["confidence"] >= threshold
                ]
                if row["kind"] == "roi_proxy":
                    if pred:
                        proxy_bits |= 1 << index
                else:
                    counts = match(pred, [g for g in row["truth"] if g["class_id"] == label])
                    tp += counts["tp"]
                    fp += counts["fp"]
                    if counts["fp"]:
                        image_bits |= 1 << index
            clean_bits = sum(
                1 << i
                for i, r in enumerate(clean_rows)
                if any(p["class_id"] == label and p["confidence"] >= threshold for p in r["predictions"])
            )
            clean_boxes = sum(
                p["class_id"] == label and p["confidence"] >= threshold
                for r in clean_rows
                for p in r["predictions"]
            )
            if (
                fp <= box_budget
                and image_bits.bit_count() <= image_budget
                and not proxy_bits
                and clean_bits.bit_count() <= clean_budget
                and (clean_box_budget is None or clean_boxes <= clean_box_budget)
            ):
                curves.append((tp, fp, image_bits, proxy_bits, threshold, clean_bits, clean_boxes))
        by_budget = {}
        for state in states:
            for curve in curves:
                trial = (
                    state[0] + curve[0],
                    state[1] + curve[1],
                    state[2] | curve[2],
                    state[3] | curve[3],
                    state[4] + [curve[4]],
                    state[5] | curve[5],
                    state[6] + curve[6],
                )
                if (
                    trial[1] > box_budget
                    or trial[2].bit_count() > image_budget
                    or trial[3]
                    or trial[5].bit_count() > clean_budget
                    or (clean_box_budget is not None and trial[6] > clean_box_budget)
                ):
                    continue
                bucket = by_budget.setdefault(trial[1], {})
                state_key = (trial[2], trial[5], trial[6] if clean_box_budget is not None else 0)
                existing = bucket.get(state_key)
                if existing is None or (trial[0], sum(trial[4])) > (existing[0], sum(existing[4])):
                    bucket[state_key] = trial
        states = []
        for possibilities in by_budget.values():
            ordered = sorted(
                possibilities.values(), key=lambda s: (s[0], -s[2].bit_count(), sum(s[4])), reverse=True
            )
            states.extend(ordered[:width])
        if not states:
            raise ValueError("No feasible threshold state")
    best = max(states, key=lambda s: (s[0], -s[1], -s[2].bit_count(), sum(s[4])))
    thresholds = best[4] + [1.0]
    result = measured(rows, thresholds)
    assert (
        result["fp"] <= box_budget
        and result["fp_flagged_full_images"] <= image_budget
        and result["roi_proxy_flags"] == 0
    )
    return thresholds, result
