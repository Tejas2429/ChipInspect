"""Choose checkpoints by recall under measured false-alarm limits, never by AP alone."""

import math


def qualifies(metrics, clean, reference, clean_reference, *, factor=0.8, require_gain=True):
    if not math.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("False-alarm budget factor must be in (0, 1]")
    fields = ["tp", "fp", "fn", "images", "fp_flagged_full_images", "roi_proxy_images", "roi_proxy_flags"]
    for values in [metrics, reference]:
        if any(type(values.get(k)) is not int or values[k] < 0 for k in fields):
            raise ValueError("Incomplete or invalid AOI counts")
    for values in [clean, clean_reference]:
        if any(
            type(values.get(k)) is not int or values[k] < 0
            for k in ["images", "flagged_images", "false_boxes"]
        ):
            raise ValueError("Incomplete or invalid clean-image counts")
    if (
        metrics["images"] != reference["images"]
        or metrics["tp"] + metrics["fn"] != reference["tp"] + reference["fn"]
        or metrics["roi_proxy_images"] != reference["roi_proxy_images"]
        or clean["images"] != clean_reference["images"]
    ):
        raise ValueError("Candidate and reference must use exactly the same evaluation cohort/scope")
    return (
        (not require_gain or metrics["tp"] > reference["tp"])
        and metrics["fp"] <= math.floor(reference["fp"] * factor)
        and metrics["fp_flagged_full_images"] <= math.floor(reference["fp_flagged_full_images"] * factor)
        and metrics["roi_proxy_flags"] <= reference["roi_proxy_flags"]
        and clean["flagged_images"] <= clean_reference["flagged_images"]
        and clean["false_boxes"] <= clean_reference["false_boxes"]
    )


def select_checkpoint(trials, reference, clean_reference, *, factor=0.8):
    if len({t["candidate_id"] for t in trials}) != len(trials):
        raise ValueError("Checkpoint/profile IDs must be unique")
    eligible = [
        t for t in trials if qualifies(t["metrics"], t["clean"], reference, clean_reference, factor=factor)
    ]
    return max(
        eligible,
        key=lambda t: (
            t["metrics"]["tp"],
            -t["metrics"]["fp"],
            -t["metrics"]["fp_flagged_full_images"],
            -t["clean"]["flagged_images"],
        ),
        default=None,
    )
