"""Freeze a small-defect fine-tuning experiment using never-used source groups."""

import hashlib
import json
import shutil
from pathlib import Path

import yaml

from core.dataset import CLASSES


def main():
    root = Path("data/aoi_next_batch")
    if (root / "manifest.json").exists():
        raise RuntimeError("Next-batch protocol already frozen")
    old = json.loads(Path("data/aoi/manifest.json").read_text())
    source = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    used_groups = {r["group"] for r in old["splits"]["train"]}
    unused = [r for r in source["partitions"]["adaptation"] if r["group"] not in used_groups]
    test_full = unused[:512]
    test_groups = {r["group"] for r in test_full}
    extra_train = [r for r in unused[512:] if r["group"] not in test_groups][:1024]
    assert len(test_full) == 512 and len(extra_train) == 1024
    hard = [r for r in old["splits"]["train"] if r["kind"] == "full" and r["truth"]]
    hard.sort(
        key=lambda r: min((g["box"][2] - g["box"][0]) * (g["box"][3] - g["box"][1]) for g in r["truth"])
    )
    selected, seen = [], set()
    buckets = {c: [r for r in hard if any(g["class_id"] == c for g in r["truth"])] for c in range(5)}
    while len(selected) < 1024:
        before = len(selected)
        for c in range(5):
            while buckets[c] and buckets[c][0]["id"] in seen:
                buckets[c].pop(0)
            if buckets[c] and len(selected) < 1024:
                row = buckets[c].pop(0)
                selected.append(row)
                seen.add(row["id"])
        if len(selected) == before:
            raise RuntimeError("Not enough class-balanced positive images")
    train = (
        selected
        + [{**r, "kind": "full"} for r in extra_train]
        + [r for r in old["splits"]["train"] if r["kind"] == "roi_proxy"][:512]
    )
    splits = {"train": train, "val": old["splits"]["val"], "test": [{**r, "kind": "full"} for r in test_full]}
    root.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        for index, row in enumerate(splits[split]):
            image_dir, label_dir = root / "images" / split, root / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            path = image_dir / f"{index:05d}{Path(row['path']).suffix}"
            content = Path(row["path"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == row["sha256"]
            shutil.copyfile(row["path"], path)
            # ROI proxies may omit dimensions; they have no boxes.
            width, height = row.get("width", 96), row.get("height", 96)
            lines = []
            for g in row["truth"]:
                x1, y1, x2, y2 = g["box"]
                lines.append(
                    f"{g['class_id']} {(x1 + x2) / 2 / width} {(y1 + y2) / 2 / height} {(x2 - x1) / width} {(y2 - y1) / height}"
                )
            (label_dir / (path.stem + ".txt")).write_text("\n".join(lines))
    prior_tests = set()
    for path in [
        Path("data/aoi/manifest.json"),
        Path("data/aoi_recall_v2/manifest.json"),
        Path("data/aoi_verifier_v3/manifest.json"),
    ]:
        prior_tests |= {r["group"] for r in json.loads(path.read_text())["splits"]["test"]}
    prior_tests |= {r["group"] for r in source["selected"]["sealed_test"]}
    assert not test_groups & (prior_tests | {r["group"] for r in train} | {r["group"] for r in splits["val"]})
    baseline = Path("artifacts/models/aoi_next_batch_baseline")
    shutil.copytree("artifacts/models/aoi", baseline)
    manifest = {
        "splits": splits,
        "baseline_metadata_sha256": hashlib.sha256((baseline / "metadata.json").read_bytes()).hexdigest(),
        "protocol": "Fixed two-epoch fine-tune at 416, batch 8, CPU4, freeze first five modules, AdamW lr0 0.00015, warmup 0.5. Train 1,024 class-balanced small-defect original positives, 1,024 unused adaptation photos, 512 train ROI negatives. Best checkpoint by old validation only. Fit validation class thresholds with/without the frozen AOI verifier, requiring higher TP within current-model FP-box/image/proxy budgets, preferring 80% budgets; select by TP then fewer false boxes. External VisA normal development PCB1/2 must not increase flagged images. Open fresh AOI and VisA PCB3/4 final once after freezing. Accept only higher fresh AOI TP with no increase in FP boxes/FP images/proxy flags and no increase in external-clean flags. Do not tune on final results.",
        "test_freshness": "Unused original adaptation groups never used by prior training or inference, excluding every prior test/validation/training group. Same source collection; physical board identity unknown.",
        "clean_evaluation": "VisA author-normal images are external domain, not target-camera AOI clean certification. Manual verified-clean review export supported separately; no crop proxies may be called verified clean.",
    }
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
    Path("docs/next-batch-protocol.json").write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "splits"}, indent=2)
    )
    print({k: len(v) for k, v in splits.items()}, flush=True)


if __name__ == "__main__":
    main()
