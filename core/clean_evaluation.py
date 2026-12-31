"""Evaluate explicit source-normal full images separately from ROI proxies."""

import math


def clean_metrics(rows):
    for row in rows:
        if (
            row.get("kind") != "verified_clean"
            or row.get("is_clean") is not True
            or row.get("truth")
            or not row.get("label_source")
        ):
            raise ValueError(
                "Clean evaluation requires explicit full-image normal labels and provenance; no ROI proxies"
            )
    total = len(rows)
    flags = sum(bool(r["predictions"]) for r in rows)
    if not total:
        return {
            "images": 0,
            "flagged_images": 0,
            "false_boxes": 0,
            "false_alarm_rate": None,
            "wilson_95_interval": None,
        }
    z, rate = 1.959963984540054, flags / total
    center = (rate + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return {
        "images": total,
        "flagged_images": flags,
        "false_boxes": sum(len(r["predictions"]) for r in rows),
        "false_alarm_rate": rate,
        "wilson_95_interval": [max(0, center - half), min(1, center + half)],
        "scope": "Predicted-region flag rate on source-labeled visually normal images; not automatic factory rejection or electrical certification",
    }
