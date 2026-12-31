"""Create an ignored, portable local research demo pack from validation images only."""

import json
import shutil
from pathlib import Path


def main():
    manifest = json.loads(Path("data/pcb/manifest.json").read_text())
    directory = Path("artifacts/demo")
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for entry in manifest["splits"]["val"][:20]:
        item = {"id": entry["id"]}
        for kind in ["image", "template"]:
            path = Path(entry[kind])
            shutil.copy2(path, directory / path.name)
            item[kind] = path.name
        entries.append(item)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "split": "val",
                "entries": entries,
                "terms": "DeepPCB research use only. Local demo pack; do not redistribute.",
            },
            indent=2,
        )
    )
    print(f"Prepared {len(entries)} local validation examples for native and Docker UI")


if __name__ == "__main__":
    main()
