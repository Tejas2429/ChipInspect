"""Small, reproducible normal-only PCB anomaly experiment, separate from defect detector training."""

import json
import shutil
from pathlib import Path


def main():
    manifest = json.loads(Path("data/pcb/manifest.json").read_text())
    for split, count in [("train", 80), ("val", 24)]:
        output = Path("data/pcb_normals") / split
        output.mkdir(parents=True, exist_ok=True)
        # Spread samples across the existing split rather than taking only one source folder.
        entries = manifest["splits"][split]
        step = max(1, len(entries) // count)
        for entry in entries[::step][:count]:
            shutil.copy2(entry["template"], output / (entry["id"] + ".jpg"))
    print("Prepared normal train/val template subsets. No official test image was used.")


if __name__ == "__main__":
    main()
