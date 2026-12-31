"""Exercise a real running server. Saves real inference and service-latency evidence."""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import requests

from core.evaluation import latency_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8017")
    parser.add_argument("--output", type=Path, default=Path("docs/live-smoke.json"))
    args = parser.parse_args()
    base = args.url.rstrip("/")
    manifest = json.loads(Path("data/pcb/manifest.json").read_text())
    validation = manifest["splits"]["val"]
    entries = validation[:: max(1, len(validation) // 10)][:10]
    assert requests.get(base + "/health", timeout=10).status_code == 200
    assert requests.get(base + "/ready", timeout=60).status_code == 200

    def inspect(entry, mode):
        files = {"file": (Path(entry["image"]).name, Path(entry["image"]).read_bytes(), "image/jpeg")}
        if mode == "reference":
            files["reference"] = ("normal.jpg", Path(entry["template"]).read_bytes(), "image/jpeg")
        start = time.perf_counter()
        response = requests.post(base + "/inspect", files=files, data={"mode": mode}, timeout=120)
        response.raise_for_status()
        assert response.status_code == 201, response.text
        return response.json(), (time.perf_counter() - start) * 1000

    real, timing = [], []
    for entry in entries:
        result, elapsed = inspect(entry, "yolo")
        real.append(result)
        timing.append(elapsed)
    assert sum(len(item["detections"]) for item in real) > 0, (
        "Model produced no defects on the validation examples"
    )
    clean = [inspect({**entry, "image": entry["template"]}, "yolo")[0] for entry in entries]
    clean_no_detections = sum(not item["detections"] for item in clean)
    assert clean_no_detections > 0, "No clean validation example reached the no-detection branch"
    reference, _ = inspect(entries[0], "reference")
    record = real[0]
    response = requests.get(base + record["annotated_url"], timeout=30)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    review = requests.post(
        base + f"/inspections/{record['id']}/review",
        json={"verdict": "uncertain", "notes": "Automated integration check, not human ground truth"},
        timeout=30,
    )
    assert review.status_code == 200 and review.json()["review"]["verdict"] == "uncertain"
    for format in ["csv", "json"]:
        assert requests.get(base + "/exports/" + format, timeout=30).status_code == 200
    malformed = requests.post(base + "/inspect", files={"file": ("bad.png", b"bad")}, timeout=30)
    assert malformed.status_code == 422
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        concurrent_results = list(pool.map(lambda e: inspect(e, "yolo"), entries[:3]))
    metrics = requests.get(base + "/metrics", timeout=30).text
    assert "chipinspect_inference_seconds_count" in metrics
    report = {
        "server": base,
        "validation_images": len(real),
        "real_yolo_detections": sum(len(r["detections"]) for r in real),
        "clean_validation_images": len(clean),
        "clean_without_detections": clean_no_detections,
        "validation_ids": [entry["id"] for entry in entries],
        "api_end_to_end_latency": latency_summary(timing),
        "concurrency": 3,
        "concurrent_successes": len(concurrent_results),
        "reference_differences": len(reference["detections"]),
        "image_review_export_bad_upload_metrics": "passed",
        "example_inspection_id": record["id"],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
