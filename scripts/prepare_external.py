"""Audit a separately sourced dataset and seal group-separated test IDs before inference."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from core.external_data import COMMON_CLASSES, perceptual_hash, read_coco
from core.images import decode_image


def main():
    destination = Path("data/external/dspcbsd/manifest.json")
    if destination.exists():
        raise FileExistsError("External protocol is already frozen; do not silently resplit")
    records = sorted(read_coco(Path("data/external/dspcbsd/raw/Data_COCO")), key=lambda r: r["id"])
    prior = json.loads(Path("data/pcb/manifest.json").read_text())
    prior_bytes, prior_pixels, prior_perceptual = set(), set(), []
    for entries in prior["splits"].values():
        for entry in entries:
            for key in ["image", "template"]:
                content = Path(entry[key]).read_bytes()
                image = decode_image(content)
                prior_bytes.add(hashlib.sha256(content).hexdigest())
                prior_pixels.add(hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest())
                ph, thumb = perceptual_hash(image)
                prior_perceptual.append((ph, thumb))
    parents = list(range(len(records)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(a, b):
        parents[find(b)] = find(a)

    buckets, pixels, thumbs, phashes = {}, {}, [], []
    overlaps, prior_near, near_edges, conflicting = [], [], 0, set()
    for index, row in enumerate(records):
        content = Path(row["path"]).read_bytes()
        image = decode_image(content)
        digest = hashlib.sha256(content).hexdigest()
        pixel_digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        ph, thumb = perceptual_hash(image)
        row.update({"sha256": digest, "pixel_sha256": pixel_digest, "phash": f"{ph:016x}"})
        if digest in prior_bytes or pixel_digest in prior_pixels:
            overlaps.append(row["id"])
        if any(
            (ph ^ old).bit_count() <= 3 and float(np.mean((thumb - other) ** 2)) < 0.002
            for old, other in prior_perceptual
        ):
            prior_near.append(row["id"])
        if pixel_digest in pixels:
            previous = pixels[pixel_digest]
            union(previous, index)
            if records[previous]["all_truth"] != row["all_truth"]:
                conflicting.update([previous, index])
        else:
            pixels[pixel_digest] = index
        candidates = set()
        for part in range(4):
            key = (part, (ph >> (16 * part)) & 65535)
            candidates.update(buckets.get(key, []))
            buckets.setdefault(key, []).append(index)
        for other in candidates:
            if (ph ^ phashes[other]).bit_count() <= 3 and float(
                np.mean((thumb - thumbs[other]) ** 2)
            ) < 0.002:
                union(other, index)
                near_edges += 1
        thumbs.append(thumb)
        phashes.append(ph)
    excluded = set(overlaps + prior_near)
    conflict_groups = {find(i) for i in conflicting}
    seen_pixels, groups = set(), {}
    for index, row in enumerate(records):
        group = find(index)
        if row["id"] in excluded or group in conflict_groups or row["pixel_sha256"] in seen_pixels:
            continue
        seen_pixels.add(row["pixel_sha256"])
        groups.setdefault(group, []).append(row)
    partitions = {"adaptation": [], "diagnostic": [], "sealed_test": []}
    for members in groups.values():
        representative = min(r["pixel_sha256"] for r in members)
        number = (
            int(
                hashlib.sha256(("chipinspect-external-20261230-" + representative).encode()).hexdigest()[:8],
                16,
            )
            % 100
        )
        role = "adaptation" if number < 60 else "diagnostic" if number < 80 else "sealed_test"
        if any(r["id"] == "Y_000900.jpg" for r in members):
            role = "diagnostic"  # Example visually inspected during acquisition audit.
        for row in members:
            row["group"] = representative[:16]
            partitions[role].append(row)
    for rows in partitions.values():
        rows.sort(key=lambda r: hashlib.sha256(("sample-" + r["id"]).encode()).hexdigest())
    selected = {"diagnostic": partitions["diagnostic"][:256], "sealed_test": partitions["sealed_test"][:512]}
    manifest = {
        "dataset": "DsPCBSD+",
        "doi": "10.6084/m9.figshare.24970329.v1",
        "archive_sha256": hashlib.sha256(Path("data/external/dspcbsd/DsPCBSD.zip").read_bytes()).hexdigest(),
        "shared_class_map": COMMON_CLASSES,
        "prior_exact_overlap": overlaps,
        "prior_near_overlap_candidates_excluded": prior_near,
        "external_near_duplicate_edges": near_edges,
        "conflicting_duplicate_groups_excluded": len(conflict_groups),
        "groups": len(groups),
        "source_images": len(records),
        "partition_counts": {k: len(v) for k, v in partitions.items()},
        "verified_clean_images": sum(r["is_clean"] for r in records),
        "selected_class_counts": {
            k: dict(Counter(g["class_id"] for r in v for g in r["truth"])) for k, v in selected.items()
        },
        "selected": selected,
        "partitions": partitions,
        "protocol": "Compare frozen previous/improved pipelines on diagnostic only; choose any fixes there. Sealed test is not used for fitting, calibration or choosing fixes. No clean images may be inferred from unsupported labels.",
        "limitations": "Separate collection and no detected overlap with prior images; complete physical-board/acquisition independence cannot be proven from provided metadata. Perceptual grouping is conservative, not board identity.",
    }
    destination.write_text(json.dumps(manifest, indent=2))
    protocol = {k: v for k, v in manifest.items() if k not in ["selected", "partitions"]}
    protocol["manifest_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    Path("docs/external-protocol.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
