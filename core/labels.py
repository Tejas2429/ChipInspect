"""Export only explicit complete human labels; empty corrections are not clean labels."""

from core.dataset import CLASSES

LABEL_CLASSES = CLASSES + [
    "hole_breakout",
    "conductor_scratch",
    "conductor_foreign_object",
    "base_material_foreign_object",
]


def curated_coco(records):
    images, annotations, rejected = [], [], []
    for record in records:
        review = record.get("review") or {}
        clean = review.get("clean_status")
        boxes = review.get("corrected_detections", [])
        complete = review.get("labels_complete") is True
        valid = (
            complete
            and review.get("verdict") != "uncertain"
            and ((clean == "verified_clean" and not boxes) or (clean == "defective" and bool(boxes)))
        )
        if not valid or any(b["class_name"] not in LABEL_CLASSES for b in boxes):
            rejected.append(record["id"])
            continue
        image_id = len(images) + 1
        images.append(
            {
                "id": image_id,
                "file_name": "images/" + record["id"] + ".png",
                "width": record["width"],
                "height": record["height"],
                "inspection_id": record["id"],
                "source_sha256": record["sha256"],
                "model_version": record["model_version"],
                "class_mapping_version": record["class_mapping_version"],
                "review": review,
                "review_event_id": record.get("review_event_id"),
                "board_id": review.get("board_id", ""),
                "capture_session": review.get("capture_session", ""),
                "is_verified_clean": clean == "verified_clean",
            }
        )
        for box in boxes:
            x1, y1, x2, y2 = box["box"]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": LABEL_CLASSES.index(box["class_name"]) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
    return {
        "info": {
            "description": "ChipInspect complete reviewed visual labels; not automatic predictions or electrical certification",
            "taxonomy_version": "pcb-review-union10-v1",
            "review_policy": "explicit labels_complete and verified_clean/defective status; uncertain/incomplete reviews excluded",
            "rejected_inspection_ids": rejected,
        },
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(LABEL_CLASSES)],
    }
