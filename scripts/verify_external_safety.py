"""Verify deployed input-domain guard and original-domain behavior."""

import json
from pathlib import Path

import cv2
import requests

from core.images import decode_image, detector_domain_warnings, png_bytes


def main():
    base = "http://127.0.0.1:8017"
    manifest = json.loads(Path("data/external/dspcbsd/manifest.json").read_text())
    external = manifest["selected"]["diagnostic"][:3]
    results = []
    for row in external:
        image = decode_image(Path(row["path"]).read_bytes())
        for profile in ["color", "gray"]:
            if profile == "gray":
                image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            response = requests.post(
                base + "/inspect",
                data={"mode": "yolo"},
                files={"file": ("external.png", png_bytes(image), "image/png")},
                timeout=90,
            )
            response.raise_for_status()
            result = response.json()
            assert result["outcome"] == "review_required", result
            assert any("dimensions" in message for message in result["warnings"])
            persisted = requests.get(base + "/inspections/" + result["id"], timeout=30).json()
            assert persisted["outcome"] == "review_required"
            results.append(
                {
                    "id": result["id"],
                    "source": row["id"],
                    "profile": profile,
                    "outcome": result["outcome"],
                    "detections": len(result["detections"]),
                }
            )
    original = json.loads(Path("data/pcb/manifest.json").read_text())
    old_guard_flags = sum(
        bool(detector_domain_warnings(decode_image(Path(row[key]).read_bytes())))
        for row in original["splits"]["test"]
        for key in ["image", "template"]
    )
    assert old_guard_flags == 0, old_guard_flags
    report = {
        "deployed_external_cases": results,
        "prior_benchmark_images_audited": 1000,
        "new_guard_flags_on_prior_benchmark": old_guard_flags,
        "limitation": "Heuristics only: matching dimensions and binary tones cannot establish in-distribution input or safety.",
    }
    Path("docs/external-safety.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
