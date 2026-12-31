"""Freeze adaptation/validation/fresh-test protocol before AOI training."""

import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import yaml

from core.dataset import CLASSES
from core.images import decode_image, png_bytes


def normal_crop(image, annotations, seed):
    """Annotation-free ROI proxy, not a verified clean board."""
    rng = random.Random(seed)
    height, width = image.shape[:2]
    size = 96
    if min(height, width) < size:
        return None
    for _ in range(128):
        x, y = rng.randrange(width - size + 1), rng.randrange(height - size + 1)
        if any(
            x < g["box"][2] + 12
            and x + size > g["box"][0] - 12
            and y < g["box"][3] + 12
            and y + size > g["box"][1] - 12
            for g in annotations
        ):
            continue
        crop = image[y : y + size, x : x + size]
        if float(np.std(crop)) > 10:
            return crop
    return None


def main():
    root = Path("data/aoi")
    if (root / "manifest.json").exists():
        raise RuntimeError("Refusing to overwrite the frozen AOI protocol")
    source_path = Path("data/external/dspcbsd/manifest.json")
    source = json.loads(source_path.read_text())
    exposed_groups = {row["group"] for row in source["selected"]["sealed_test"]}
    fresh = [r for r in source["partitions"]["sealed_test"] if r["group"] not in exposed_groups]
    splits = {
        "train": source["partitions"]["adaptation"][:4096],
        "val": source["partitions"]["diagnostic"][:512],
        "test": fresh[:512],
    }
    manifest = {
        "source_manifest_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "splits": {},
        "classes": CLASSES,
        "supported_class_ids": list(range(5)),
        "verified_clean_full_images": 0,
        "protocol": "Fine-tune DeepPCB YOLO11n on raw AOI RGB. Fixed eight epochs at 320, frozen first ten modules, CPU. Best epoch by validation only. Select shared scalar threshold on validation maximizing recall subject to precision>=0.75, false boxes/full-image<=0.10, and annotation-free ROI flag rate<=0.05; if infeasible minimize violation then maximize F2, disclose failure. Final test unopened for inference until candidate frozen. Compare installed DeepPCB model on identical raw inputs.",
        "negative_scope": "96px annotation-free ROI proxies with 12px annotation exclusion margin. Derived using all nine source labels. Not verified clean boards; proxy flag rate is not production clean-board FPR. Unsupported full-image defects retain is_clean=false even if shared labels empty.",
        "freshness": "Final groups exclude all 512 images/groups inspected in previous external test; adaptation, validation and final groups are disjoint. Source image deduplication was performed before these partitions. Physical board identity remains unknown.",
    }
    for split, records in splits.items():
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        prepared, negatives = [], 0
        target = 1024 if split == "train" else 256
        for index, row in enumerate(records):
            path = images / f"full-{index:05d}.jpg"
            content = Path(row["path"]).read_bytes()
            if hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Source changed")
            shutil.copyfile(row["path"], path)
            lines = []
            for g in row["truth"]:
                x1, y1, x2, y2 = g["box"]
                lines.append(
                    f"{g['class_id']} {(x1 + x2) / 2 / row['width']} {(y1 + y2) / 2 / row['height']} {(x2 - x1) / row['width']} {(y2 - y1) / row['height']}"
                )
            (labels / (path.stem + ".txt")).write_text("\n".join(lines))
            prepared.append({**row, "path": str(path.resolve()), "kind": "full"})
            if negatives < target:
                crop = normal_crop(decode_image(content), row["all_truth"], row["sha256"])
                if crop is not None:
                    crop_path = images / f"roi-{index:05d}.png"
                    crop_data = png_bytes(crop)
                    crop_path.write_bytes(crop_data)
                    (labels / (crop_path.stem + ".txt")).write_text("")
                    prepared.append(
                        {
                            "id": row["id"] + "-roi",
                            "path": str(crop_path.resolve()),
                            "sha256": hashlib.sha256(crop_data).hexdigest(),
                            "truth": [],
                            "all_truth": [],
                            "is_clean": False,
                            "kind": "roi_proxy",
                            "group": row["group"],
                            "width": 96,
                            "height": 96,
                        }
                    )
                    negatives += 1
        manifest["splits"][split] = prepared
        print(f"{split}: {len(records)} full images, {negatives} ROI proxies", flush=True)
    groups = {key: {r["group"] for r in value} for key, value in manifest["splits"].items()}
    assert not (
        groups["train"] & groups["val"]
        or groups["train"] & groups["test"]
        or groups["val"] & groups["test"]
        or groups["test"] & exposed_groups
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (root / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": dict(enumerate(CLASSES)),
            }
        )
    )
    Path("docs/aoi-training-protocol.json").write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "splits"}, indent=2)
    )


if __name__ == "__main__":
    main()
