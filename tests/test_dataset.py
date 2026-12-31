import json

import numpy as np
import pytest
from PIL import Image

from core.dataset import prepare


def test_prepare_source_pairs_mapping_and_official_test(tmp_path):
    source = tmp_path / "upstream"
    base = source / "PCBData"
    base.mkdir(parents=True)
    rows = []
    for index in range(8):
        group = f"g{index // 2}"
        directory = base / group / group
        directory.mkdir(parents=True, exist_ok=True)
        label_dir = base / group / (group + "_not")
        label_dir.mkdir(exist_ok=True)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[index + 1 : 30, 10:30] = 255
        Image.fromarray(image).save(directory / f"{index}_test.jpg")
        Image.fromarray(image).save(directory / f"{index}_temp.jpg")
        (label_dir / f"{index}.txt").write_text("10 10 30 30 6\n")
        rows.append(f"{group}/{group}/{index}.jpg {group}/{group}_not/{index}.txt")
    (base / "trainval.txt").write_text("\n".join(rows[:6]))
    (base / "test.txt").write_text("\n".join(rows[6:]))
    output = tmp_path / "prepared"
    manifest = prepare(source, output)
    assert manifest["counts"]["test"] == 2
    assert {e["id"] for e in manifest["splits"]["test"]} == {"6", "7"}
    assert sum(manifest["counts"].values()) == 8
    assert (output / "labels/test/6.txt").read_text().startswith("5 ")
    assert json.loads((output / "manifest.json").read_text())["seed"] == 42
    with pytest.raises(FileExistsError):
        prepare(source, output)
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "invalid", val_ratio=1)
