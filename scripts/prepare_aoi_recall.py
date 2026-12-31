"""Freeze another untouched group-disjoint AOI holdout and baseline bundle."""

import hashlib
import json
import shutil
from pathlib import Path

from core.images import decode_image, png_bytes
from scripts.prepare_aoi import normal_crop


def main():
    root = Path("data/aoi_recall_v2")
    if (root / "manifest.json").exists():
        raise RuntimeError("Frozen recall protocol already exists")
    source = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    previous = json.loads(Path("data/aoi/manifest.json").read_text())
    excluded = {r["group"] for r in source["selected"]["sealed_test"]} | {
        r["group"] for r in previous["splits"]["test"]
    }
    old_val_groups = {r["group"] for r in previous["splits"]["val"]}
    extra_val = [r for r in source["partitions"]["diagnostic"] if r["group"] not in old_val_groups][:512]
    fresh = [r for r in source["partitions"]["sealed_test"] if r["group"] not in excluded][:512]
    assert len(extra_val) == len(fresh) == 512
    (root / "proxies").mkdir(parents=True, exist_ok=True)
    splits = {"val": list(previous["splits"]["val"]), "test": []}
    for split, rows in [("val", extra_val), ("test", fresh)]:
        for index, row in enumerate(rows):
            content = Path(row["path"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == row["sha256"]
            splits[split].append({**row, "kind": "full"})
            crop = normal_crop(decode_image(content), row["all_truth"], row["sha256"])
            if crop is not None:
                data = png_bytes(crop)
                path = root / "proxies" / f"{split}-{index:04d}.png"
                path.write_bytes(data)
                splits[split].append(
                    {
                        "id": row["id"] + "-roi",
                        "path": str(path.resolve()),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "truth": [],
                        "all_truth": [],
                        "kind": "roi_proxy",
                        "is_clean": False,
                        "group": row["group"],
                        "width": 96,
                        "height": 96,
                    }
                )
    groups = {key: {r["group"] for r in rows} for key, rows in splits.items()}
    train_groups = {r["group"] for r in previous["splits"]["train"]}
    assert not (groups["test"] & (groups["val"] | train_groups | excluded) or groups["val"] & train_groups)
    hashes = [{r["sha256"] for r in rows} for rows in splits.values()]
    assert not hashes[0] & hashes[1]
    baseline = Path("artifacts/models/aoi_before_recall_v2")
    if baseline.exists():
        raise RuntimeError("Baseline snapshot already exists")
    shutil.copytree("artifacts/models/aoi", baseline)
    protocol = {
        "baseline_metadata_sha256": hashlib.sha256((baseline / "metadata.json").read_bytes()).hexdigest(),
        "profiles": [320, 416, 512],
        "selection": "Validation only: deterministic beam search over five class thresholds at each inference size. Maximize TP subject to FP-box count, full-image FP-flag count and ROI proxy-flag count budgets. First try 80% of baseline FP boxes and 85% of baseline FP images, with zero ROI flags; if no recall gain use exact baseline FP/image budgets with zero ROI flags. Select highest validation TP, then fewer false boxes, fewer flagged images, then smaller input size. No weight training or final-test tuning.",
        "fresh_acceptance": "Deploy only if paired fresh recall strictly improves and FP boxes, FP-flagged full images and ROI proxy flags each do not exceed frozen baseline. A failure is reported without tuning on test.",
        "limits": "Same AOI collection; physical board identities unknown. No verified clean boards. ROI negatives are annotation-free proxies, not production clean-board FPR. Five supported classes only; manual review remains mandatory.",
        "counts": {
            k: {
                "full": sum(r["kind"] == "full" for r in v),
                "roi_proxy": sum(r["kind"] == "roi_proxy" for r in v),
            }
            for k, v in splits.items()
        },
    }
    manifest = {**protocol, "excluded_previous_test_groups": sorted(excluded), "splits": splits}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    protocol["manifest_sha256"] = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    Path("docs/aoi-recall-v2-protocol.json").write_text(json.dumps(protocol, indent=2))
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
