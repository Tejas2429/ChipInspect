"""Freeze full training replay and the last untouched AOI source groups."""

import shutil
from pathlib import Path

import yaml
from PIL import Image

from core.dataset import CLASSES
from core.dataset_validation import replay_union, validate_splits
from core.evaluation import labels_to_boxes
from core.images import decode_image, png_bytes
from scripts.prepare_aoi import normal_crop
from scripts.recover_aoi import digest, read, write_new

ROOT = Path("data/aoi_full_replay")
BASE = Path("artifacts/models/aoi_full_replay_baseline")
CONFIG = {
    "epochs": 4,
    "imgsz": 320,
    "inference_imgsz": 416,
    "batch": 16,
    "threads": 4,
    "freeze": 10,
    "optimizer": "AdamW",
    "lr0": 0.0001,
    "warmup_epochs": 0.5,
    "warmup_bias_lr": 0.0001,
    "save_period": 1,
    "seed": 42,
    "name": "aoi_full_replay",
}


def main():
    if (ROOT / "manifest.json").exists() or BASE.exists():
        raise RuntimeError("Full-replay allocation/baseline already frozen")
    source = read("data/external/dspcbsd/manifest.json")
    original = read("data/aoi/manifest.json")["splits"]["train"]
    extension = read("data/aoi_next_batch/manifest.json")["splits"]["train"]
    train = replay_union(original, extension)
    val = read("data/aoi_verifier_v3/manifest.json")["splits"]["val"]
    used, prior = set(), {}
    for path in Path("data").glob("aoi*/manifest.json"):
        prior[str(path)] = digest(path)
        used.update(r["group"] for rows in read(path)["splits"].values() for r in rows)
    used.update(r["group"] for rows in source["selected"].values() for r in rows)
    fresh = [r for rows in source["partitions"].values() for r in rows if r["group"] not in used]
    if len(fresh) < 300:
        raise ValueError("Not enough untouched groups; provide a new independent dataset")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "proxies").mkdir(exist_ok=True)
    test = []
    for index, row in enumerate(fresh):
        test.append({**row, "kind": "full"})
        assert digest(row["path"]) == row["sha256"]
        crop = normal_crop(decode_image(Path(row["path"]).read_bytes()), row["all_truth"], row["sha256"])
        if crop is not None:
            path = ROOT / "proxies" / f"{index:04d}.png"
            path.write_bytes(png_bytes(crop))
            test.append(
                {
                    "id": row["id"] + "-roi",
                    "path": str(path.resolve()),
                    "sha256": digest(path),
                    "truth": [],
                    "kind": "roi_proxy",
                    "is_clean": False,
                    "group": row["group"],
                    "width": crop.shape[1],
                    "height": crop.shape[0],
                }
            )
    audit = validate_splits({"train": train, "val": val, "test": test})
    # Preserve source provenance in rows; materialized files are independently checked.
    label_count = 0
    for split, rows in [("train", train), ("val", val)]:
        images, labels = ROOT / "images" / split, ROOT / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(rows):
            source_path = Path(row["path"])
            with Image.open(source_path) as image:
                width, height = image.size
            row["width"], row["height"] = width, height
            target = images / f"{index:05d}{source_path.suffix}"
            shutil.copy2(source_path, target)
            if digest(target) != row["sha256"]:
                raise ValueError("Materialized image changed")
            text = []
            for gt in row["truth"]:
                x1, y1, x2, y2 = gt["box"]
                text.append(
                    f"{gt['class_id']} {(x1 + x2) / 2 / width} {(y1 + y2) / 2 / height} {(x2 - x1) / width} {(y2 - y1) / height}"
                )
            label_path = labels / (target.stem + ".txt")
            label_path.write_text("\n".join(text))
            restored = labels_to_boxes(label_path, width, height)
            if len(restored) != len(row["truth"]):
                raise ValueError("Label count mismatch")
            for actual, expected in zip(restored, row["truth"], strict=True):
                if (
                    actual["class_id"] != expected["class_id"]
                    or max(abs(a - b) for a, b in zip(actual["box"], expected["box"], strict=True)) > 1e-6
                ):
                    raise ValueError("Label conversion changed annotations")
            label_count += len(restored)
    shutil.copytree("artifacts/models/aoi", BASE)
    protocol = {
        "configuration": CONFIG,
        "baseline_metadata_sha256": digest(BASE / "metadata.json"),
        "baseline_weights_sha256": digest(BASE / "best.pt"),
        "prior_manifest_sha256": prior,
        "source_manifest_sha256": digest("data/external/dspcbsd/manifest.json"),
        "original_train_examples": len(original),
        "replay_coverage": "100% of original image hashes, plus deduplicated next-batch training extension",
        "selection": "Save every epoch; evaluate all four checkpoints at fixed 416 inference. For each compare raw detector and existing train-only verifier profiles. Select highest validation TP subject to <=80% of accepted FP-box and FP-image counts, zero ROI flags, and no increase in external-clean development flags or boxes. Require TP strictly above baseline. Do not select by Ultralytics best mAP. Freeze exactly one qualified winner before final inference. If none qualifies, leave final images sealed and keep installed model.",
        "final": "Compare one qualified frozen winner against frozen accepted model on the remaining untouched AOI groups and new VisA normal images. Require higher TP with no increase in FP boxes, FP images, ROI flags, or external-normal flags/boxes. No final-set tuning.",
        "limits": "Same AOI collection; board/capture identities unavailable. External source-normal PCB images do not establish target-camera normal-board FPR. Five classes only; mandatory review unchanged.",
    }
    manifest = {
        "splits": {"train": train, "val": val, "test": test},
        "protocol": protocol,
        "clean_manifest": "data/external/visa_full_replay/manifest.json",
    }
    write_new(ROOT / "manifest.json", manifest)
    (ROOT / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(ROOT.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": dict(enumerate(CLASSES)),
            }
        )
    )
    write_new("docs/full-replay-protocol.json", {**protocol, "fresh_full_images": len(fresh), "audit": audit})
    write_new(
        "docs/full-replay-dataset-audit.json",
        {
            **audit,
            "materialized_labels_checked": label_count,
            "manifest_sha256": digest(ROOT / "manifest.json"),
        },
    )
    print(
        {
            "training": len(train),
            "validation": len(val),
            "fresh_full": len(fresh),
            "checked_labels": label_count,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
