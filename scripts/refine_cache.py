import argparse
import json
from pathlib import Path

import joblib

from core.images import decode_image
from core.verification import verify_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--verifier", type=Path, default=Path("artifacts/models/pcb_verifier"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    meta = json.loads(a.cache.with_suffix(".meta.json").read_text())
    verifier_meta = json.loads((a.verifier / "verifier.json").read_text())
    classifier = joblib.load(a.verifier / "verifier.joblib")
    classifier.n_jobs = 1
    data = Path(meta["data"])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as output:
        for line in a.cache.read_text().splitlines():
            row = json.loads(line)
            image = decode_image((data / "images" / meta["split"] / (row["id"] + ".jpg")).read_bytes())
            proposals = [
                p for p in row["predictions"] if p["confidence"] >= verifier_meta["proposal_confidence"]
            ]
            # Use the same crop coordinates as the serving detector, including older caches.
            proposals = [{**p, "box": [round(float(x), 2) for x in p["box"]]} for p in proposals]
            row["predictions"] = verify_predictions(classifier, image, proposals)
            output.write(json.dumps(row) + "\n")
    meta.update({"verifier_path": str(a.verifier.resolve()), "verifier": verifier_meta})
    a.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"refined": meta["images"], "split": meta["split"]}))


if __name__ == "__main__":
    main()
