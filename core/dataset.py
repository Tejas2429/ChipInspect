"""DeepPCB conversion. Official test membership is preserved, never used for tuning."""

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

CLASSES = ["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole"]


def convert_box(line: str, width: int, height: int) -> str:
    x1, y1, x2, y2, label = map(int, line.split())
    if not (1 <= label <= 6 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Invalid DeepPCB annotation: {line}")
    return f"{label - 1} {(x1 + x2) / (2 * width):.8f} {(y1 + y2) / (2 * height):.8f} {(x2 - x1) / width:.8f} {(y2 - y1) / height:.8f}"


def read_entries(source: Path, filename: str) -> list[dict]:
    entries = []
    for line in (source / "PCBData" / filename).read_text().splitlines():
        if not line.strip():
            continue
        image_rel, label_rel = line.split()
        base = source / "PCBData"
        image = base / image_rel
        # Upstream lists the tested image (with extension) and label path.
        if not image.exists():
            image = image.with_name(image.stem + "_test" + image.suffix)
        template = image.with_name(image.name.replace("_test", "_temp"))
        label = base / label_rel
        if not label.exists():
            label = base / (label_rel + ".txt")
        if not all(p.is_file() for p in [image, template, label]):
            raise FileNotFoundError(f"Missing image/template/label for {line}")
        entries.append(
            {
                "image": str(image.resolve()),
                "template": str(template.resolve()),
                "label": str(label.resolve()),
                "id": image.stem.replace("_test", ""),
                "source_group": image.parent.name,
            }
        )
    return entries


def prepare(source: Path, output: Path, seed: int = 42, val_ratio: float = 0.2) -> dict:
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between zero and one")
    if (output / "manifest.json").exists():
        raise FileExistsError("Prepared dataset already exists; choose a new output directory")
    trainval = read_entries(source, "trainval.txt")
    test = read_entries(source, "test.txt")
    # Source folders can contain both official train and test examples. Preserve official test;
    # use whole source folders for validation within trainval where multiple folders exist.
    groups = sorted({e["source_group"] for e in trainval})
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_groups = set()
    count = 0
    for group in groups[:-1]:
        val_groups.add(group)
        count += sum(e["source_group"] == group for e in trainval)
        if count >= len(trainval) * val_ratio:
            break
    if val_groups:
        val = [e for e in trainval if e["source_group"] in val_groups]
        train = [e for e in trainval if e["source_group"] not in val_groups]
        policy = "source-folder-disjoint train/validation; official test unchanged"
    else:
        rng.shuffle(trainval)
        n = max(1, int(len(trainval) * val_ratio))
        val, train = trainval[:n], trainval[n:]
        policy = "image-level train/validation; official test unchanged; board grouping unavailable"
    split_entries = {"train": train, "val": val, "test": test}
    seen_hashes = {}
    class_counts = {}
    for split, entries in split_entries.items():
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        counts = Counter()
        for e in entries:
            image = Path(e["image"])
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen_hashes:
                raise ValueError(f"Duplicate tested image found: {e['id']} / {seen_hashes[digest]}")
            seen_hashes[digest] = f"{split}/{e['id']}"
            e["sha256"] = digest
            with Image.open(image) as im:
                width, height = im.size
            rows = [
                convert_box(row, width, height)
                for row in Path(e["label"]).read_text().splitlines()
                if row.strip()
            ]
            counts.update(int(row.split()[0]) for row in rows)
            shutil.copy2(image, output / "images" / split / (e["id"] + ".jpg"))
            (output / "labels" / split / (e["id"] + ".txt")).write_text("\n".join(rows) + "\n")
        class_counts[split] = {CLASSES[k]: v for k, v in sorted(counts.items())}
    manifest = {
        "seed": seed,
        "policy": policy,
        "classes": CLASSES,
        "splits": split_entries,
        "counts": {k: len(v) for k, v in split_entries.items()},
        "class_counts": class_counts,
        "limitations": "Source folder is not guaranteed board identity. Official test shares source folders with trainval. Near-duplicate/crop leakage cannot be excluded. No real production clean-board set.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(output.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": CLASSES,
            }
        )
    )
    return manifest
