import argparse
import hashlib
from pathlib import Path

from core.anomaly import PatchBank
from core.images import decode_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/models/anomaly"))
    parser.add_argument("--max-images", type=int, default=100)
    args = parser.parse_args()

    def paths(directory):
        return sorted(
            p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )[: args.max_images]

    train, validation = paths(args.normal_dir), paths(args.validation_dir)
    if len(train) < 2 or len(validation) < 2:
        raise ValueError("Supply at least two independent normal training and normal validation images")
    train_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in train}
    val_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in validation}
    if train_hashes & val_hashes:
        raise ValueError("Normal training and validation contain identical images")
    model = PatchBank()
    result = model.fit(
        (decode_image(p.read_bytes()) for p in train), (decode_image(p.read_bytes()) for p in validation)
    )
    model.save(
        args.output,
        {
            **result,
            "normal_train_images": len(train),
            "normal_validation_images": len(validation),
            "train_hashes": sorted(train_hashes),
            "validation_hashes": sorted(val_hashes),
            "domain": str(args.normal_dir.resolve()),
        },
    )
    print(
        f"Saved anomaly model to {args.output}; validate on real normal/defective held-out images before use"
    )


if __name__ == "__main__":
    main()
