"""Add normal template negatives while preserving pair/source split membership."""

import hashlib
import json
import shutil
from pathlib import Path

import yaml


def main():
    source, output = Path("data/pcb"), Path("data/pcb_with_normals")
    if output.exists():
        raise FileExistsError("Choose a new output instead of overwriting a dataset experiment")
    manifest = json.loads((source / "manifest.json").read_text())
    for folder in ["images", "labels"]:
        shutil.copytree(source / folder, output / folder)
    normal_hashes = {
        split: {hashlib.sha256(Path(e["template"]).read_bytes()).hexdigest() for e in entries}
        for split, entries in manifest["splits"].items()
    }
    normal_counts = {}
    excluded = {}
    for split in ["test", "val", "train"]:
        blocked_splits = {"test": [], "val": ["test"], "train": ["val", "test"]}[split]
        blocked = set().union(
            *(normal_hashes[s] | {e["sha256"] for e in manifest["splits"][s]} for s in blocked_splits)
        )
        count, omitted = 0, 0
        for entry in manifest["splits"][split]:
            digest = hashlib.sha256(Path(entry["template"]).read_bytes()).hexdigest()
            if digest in blocked:
                omitted += 1
                continue
            name = "normal_" + entry["id"]
            shutil.copy2(entry["template"], output / "images" / split / (name + ".jpg"))
            (output / "labels" / split / (name + ".txt")).write_text("")
            count += 1
        normal_counts[split], excluded[split] = count, omitted
    manifest["normal_images"] = normal_counts
    manifest["normal_duplicates_excluded"] = excluded
    manifest["all_image_counts"] = {s: manifest["counts"][s] + n for s, n in normal_counts.items()}
    manifest["evaluation_status"] = (
        "Previously inspected benchmark: initial test false alarms informed adding normal training examples. Not a fresh external holdout."
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (output / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(output.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": manifest["classes"],
            }
        )
    )
    print(
        json.dumps(
            {k: manifest[k] for k in ["all_image_counts", "normal_duplicates_excluded", "evaluation_status"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
