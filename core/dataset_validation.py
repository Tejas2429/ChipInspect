"""Validate image/label integrity and split identity without inventing clean labels."""

import hashlib
import math
from collections import Counter
from pathlib import Path

from PIL import Image


def validate_splits(splits, *, supported_classes=range(5), verify_files=True):
    """Fail closed on leakage; missing physical identities are reported as unknown."""
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Dataset must contain named, nonempty splits")
    supported = set(supported_classes)
    ownership = {
        field: {} for field in ["id", "sha256", "pixel_sha256", "group", "board_id", "capture_session"]
    }
    counts, unknown, decoded_owners = {}, Counter(), {}
    for split, rows in splits.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or invalid split: {split}")
        seen_ids, seen_hashes = set(), set()
        count = Counter(images=0, boxes=0, verified_clean=0, roi_proxies=0)
        for row in rows:
            identity = str(row.get("id", ""))
            digest = row.get("sha256", "")
            if (
                not identity
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(f"{split}: missing ID or invalid SHA256")
            if identity in seen_ids or digest in seen_hashes:
                raise ValueError(f"{split}: duplicate ID or identical image: {identity}")
            seen_ids.add(identity)
            seen_hashes.add(digest)
            if not row.get("group"):
                raise ValueError(f"{split}: missing near-duplicate group: {identity}")
            for field, owners in ownership.items():
                value = row.get(field)
                if value is None or str(value).strip() == "":
                    if field in ["board_id", "capture_session"]:
                        unknown[field] += 1
                    continue
                if not isinstance(value, (str, int)):
                    raise ValueError(f"Invalid {field}: {identity}")
                if value in owners and owners[value] != split:
                    raise ValueError(
                        f"Cross-split {field} leakage between {owners[value]} and {split}: {identity}"
                    )
                owners[value] = split
            kind = row.get("kind")
            truth = row.get("truth")
            if kind not in {"full", "roi_proxy", "verified_clean"} or not isinstance(truth, list):
                raise ValueError(f"Unsupported record kind or missing truth: {identity}")
            if row.get("is_clean") is True:
                if kind != "verified_clean" or truth or row.get("all_truth") or not row.get("label_source"):
                    raise ValueError(f"Clean label requires explicit full-image provenance: {identity}")
                count["verified_clean"] += 1
            elif kind == "verified_clean":
                raise ValueError(f"Verified-clean record lacks explicit clean status: {identity}")
            if kind == "roi_proxy":
                if truth or row.get("is_clean") is True:
                    raise ValueError(f"ROI proxy must not be treated as a clean board: {identity}")
                count["roi_proxies"] += 1
            if verify_files:
                path = Path(row["path"])
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Image hash changed: {identity}")
                with Image.open(path) as image:
                    if image.format not in {"PNG", "JPEG", "BMP"}:
                        raise ValueError(f"Unsupported inspection image format: {identity}")
                    if image.getexif().get(274, 1) not in {None, 1}:
                        raise ValueError(
                            f"Normalize EXIF orientation and update labels before training: {identity}"
                        )
                    width, height = image.size
                    pixel_digest = hashlib.sha256(
                        f"{width}x{height}:".encode() + image.convert("RGB").tobytes()
                    ).hexdigest()
                if pixel_digest in decoded_owners and decoded_owners[pixel_digest] != split:
                    raise ValueError(f"Cross-split decoded pixel leakage: {identity}")
                decoded_owners[pixel_digest] = split
                if row.get("width", width) != width or row.get("height", height) != height:
                    raise ValueError(f"Native image dimensions disagree: {identity}")
            else:
                width, height = row.get("width"), row.get("height")
            if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
                raise ValueError(f"Invalid image dimensions: {identity}")
            for gt in truth:
                box, label = gt.get("box"), gt.get("class_id")
                if (
                    type(label) is not int
                    or label not in supported
                    or not isinstance(box, (list, tuple))
                    or len(box) != 4
                ):
                    raise ValueError(f"Invalid class or box shape: {identity}")
                if any(not isinstance(v, (float, int)) or not math.isfinite(v) for v in box):
                    raise ValueError(f"Non-finite box: {identity}")
                x1, y1, x2, y2 = box
                if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                    raise ValueError(f"Box outside native image bounds: {identity}")
                count["boxes"] += 1
            count["images"] += 1
        counts[split] = dict(count)
    return {
        "splits": counts,
        "file_integrity_checked": verify_files,
        "decoded_pixel_leakage_checked": verify_files,
        "group_disjoint": True,
        "physical_board_identity_complete": unknown["board_id"] == 0,
        "capture_session_identity_complete": unknown["capture_session"] == 0,
        "missing_identity_records": dict(unknown),
        "independence_limit": "Near-duplicate groups and hashes are checked; physical board/session independence is unknown where IDs are missing.",
    }


def replay_union(original, extension):
    """Keep every original example; deduplicate extension bytes without changing labels."""
    rows, index = [], {}
    for row in original + extension:
        digest = row["sha256"]
        if digest in index:
            previous = index[digest]
            if (
                previous["truth"] != row["truth"]
                or previous["group"] != row["group"]
                or previous.get("is_clean") != row.get("is_clean")
                or previous.get("all_truth") != row.get("all_truth")
            ):
                raise ValueError("Conflicting labels or group for identical training bytes")
            continue
        index[digest] = row
        rows.append(row)
    if not {r["sha256"] for r in original} <= set(index):
        raise ValueError("Original replay coverage is incomplete")
    return rows
