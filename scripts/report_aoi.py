"""Publish measured AOI adaptation results without changing model selection."""

import hashlib
import json
from pathlib import Path


def main():
    report = json.loads(Path("docs/aoi-fresh-comparison.json").read_text())
    manifest = json.loads(Path("data/aoi/manifest.json").read_text())
    metadata_path = Path("artifacts/models/aoi/metadata.json")
    assert hashlib.sha256(metadata_path.read_bytes()).hexdigest() == report["candidate_metadata_sha256"]
    metadata = json.loads(metadata_path.read_text())
    lines = [
        "# Real AOI training and fresh comparison",
        "",
        "Free author-hosted DsPCBSD+ images and local CPU training/inference; no paid APIs, cloud account or paid GPU. The original DeepPCB detector is preserved. The new model is exposed separately as `aoi`, with mandatory manual review.",
        "",
        "Sources: [author dataset, DOI 10.6084/m9.figshare.24970329.v1](https://figshare.com/articles/dataset/DsPCBSD_/24970329), [dataset paper](https://www.nature.com/articles/s41597-024-03656-8). Original acquisition, source archive checksums and image overlap audit are in `external-protocol.json` and `external-comparison.md`.",
        "",
        "Training: DeepPCB YOLO11n checkpoint, eight epochs maximum, CPU four threads, 320-pixel model inputs, batch 16, frozen first ten modules, seed 42. Raw RGB AOI photographs are used; the DeepPCB patch verifier is not reused because its crop appearance is from another domain. Best checkpoint is selected by validation mAP. Only five shared semantic classes are learned; pin_hole outputs are disabled. SH/short, SP/spur, SC/spurious_copper, OP/open, MB/mousebite. HB/CS/CFO/BMFO remain unsupported and must not be mapped to pin_hole or called verified clean boards.",
        "",
        "| Partition | Full AOI photographs | Annotation-free ROI proxies |",
        "|---|---:|---:|",
    ]
    for split, rows in manifest["splits"].items():
        lines.append(
            f"| {split} | {sum(r['kind'] == 'full' for r in rows)} | {sum(r['kind'] == 'roi_proxy' for r in rows)} |"
        )
    lines.extend(
        [
            "",
            manifest["freshness"],
            "",
            manifest["negative_scope"],
            "",
            "All split assignments, negative crop construction and selection rules were recorded before training. Previously evaluated external test groups are excluded from the new final holdout. Validation is development data, including previously inspected diagnostic images. No final-test inference or metric choice was used for weights, epochs, preprocessing or operating-threshold selection. The new final set is fresh held-out data from the same AOI collection, not a second independent factory collection.",
            "",
            f"Validation-selected operating threshold: **{metadata['class_thresholds'][0]}**. Constraint target: precision >=75%, false boxes/full image <=0.10 and ROI proxy flag rate <=5%; constraints met: **{metadata['selection_constraints_met']}**. If feasible, maximize recall, then F2; otherwise minimize disclosed total violation then maximize F2. These are experiment constraints, not production acceptance criteria. Exact sweep: `aoi-validation-selection.json`.",
            "",
            "| Same fresh test inputs | Recall | Precision | TP / FP / FN | False boxes/full image | ROI proxy flags | AP50 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, result in report["results"].items():
        m = result["metrics"]
        lines.append(
            f"| {name} | {m['recall']:.2%} | {m['precision']:.2%} | {m['tp']} / {m['fp']} / {m['fn']} | {m['false_boxes_per_image']:.3f} | {result['roi_proxy_false_flags']} / {result['roi_proxy_images']} ({result['roi_proxy_flag_rate']:.2%}) | {result['average_precision']['map50']:.2%} |"
        )
    old, new = (report["results"][name]["metrics"] for name in ["current_raw", "aoi_trained"])
    lines.extend(
        [
            "",
            f"AOI-trained vs installed raw baseline: recall change **{100 * (new['recall'] - old['recall']):+.2f} percentage points**; false boxes/full image change **{new['false_boxes_per_image'] - old['false_boxes_per_image']:+.3f}**. Do not compare these percentages directly with the earlier different 512-image report; this table compares paired inputs.",
            "",
            "Operating metrics match shared-class boxes at IoU 0.5. AP uses the project's ranked 101-point evaluator at proposal floor 0.05 and IoU 0.50:0.05:0.95. Raw baseline and binarized baseline use their original frozen thresholds/verifier. Timings are descriptive CPU measurements, not a controlled speed comparison.",
            "",
            "**No verified full-board clean-image false-alarm rate is available.** False boxes on defective full images and alarm rate on annotation-free 96px crops answer different questions. Crop labels depend on annotation completeness and may not represent full-board false alarms. Some native out-of-scope defects are background for this five-class task, not clean-product labels. Near-duplicate image grouping cannot prove physical board or acquisition independence. Complete board-level splits, verified clean boards and another external acquisition are still needed before production acceptance.",
            "",
            "Artifacts: `artifacts/models/aoi/{best.pt,metadata.json}`, raw paired predictions under `artifacts/aoi`, annotated examples under `artifacts/aoi/examples`, training history under `runs/aoi_rgb_cpu/results.csv`. Test plan hashes: `aoi-fresh-comparison.plan.json`; per-class metrics: `aoi-fresh-comparison.json`. Source data/model weights remain ignored by Git. DeepPCB initialization retains the original research-data licensing limitations; free access is not unrestricted commercial permission.",
            "",
            "Reproduction: `python -m scripts.prepare_aoi`; `python -m scripts.train --data data/aoi/data.yaml --model artifacts/models/pcb_external_frozen/best.pt --epochs 8 --imgsz 320 --batch 16 --threads 4 --freeze 10 --name aoi_rgb_cpu`; `python -m scripts.fit_aoi_threshold`; `python -m scripts.compare_aoi`; `python -m scripts.report_aoi`. Preparation, calibration and final evaluation refuse to overwrite frozen outputs. Reruns are reproductions, not new untouched tests. Review the source-data/model notices before sharing.",
            "",
            "Using the model: rebuild/start the local Docker stack, then select **Real AOI defect detector (research)** in the dashboard. The original **AI defect detector** remains the DeepPCB pipeline. API: `POST /inspect` with `mode=aoi`; readiness: `/ready?mode=aoi`. AOI outcomes always require review. Reviewer feedback is stored separately and does not retrain automatically.",
        ]
    )
    Path("docs/aoi-training-comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
