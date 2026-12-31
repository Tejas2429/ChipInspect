import hashlib
import json
import threading
from pathlib import Path

import cv2
import numpy as np

from core.calibration import filter_predictions
from core.dataset import CLASSES


class ModelUnavailable(RuntimeError):
    pass


class ReferenceDetector:
    version = "opencv-reference-v1"

    def predict(self, image, reference, threshold=32, min_area=8):
        if reference is None:
            raise ValueError("Reference mode requires an aligned clean reference image")
        if image.shape != reference.shape:
            raise ValueError("Reference and inspected image dimensions must match exactly")
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        normal = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        difference = cv2.absdiff(gray, normal)
        mask = np.uint8(difference >= threshold) * 255
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        detections = []
        for index in range(1, count):
            x, y, width, height, area = (int(v) for v in stats[index])
            if area < min_area:
                continue
            detections.append(
                {
                    "class_id": -1,
                    "class_name": "difference",
                    "confidence": None,
                    "box": [
                        max(0, x - 2),
                        max(0, y - 2),
                        min(image.shape[1], x + width + 2),
                        min(image.shape[0], y + height + 2),
                    ],
                    "area_pixels": area,
                }
            )
        if len(detections) > 300:
            raise ValueError("Too many differences: images may be misaligned or unsupported")
        return detections


class YoloDetector:
    def __init__(self, directory: Path):
        metadata = directory / "metadata.json"
        weights = directory / "best.pt"
        if not metadata.is_file() or not weights.is_file():
            raise ModelUnavailable("Train, calibrate and install a PCB model first; see README")
        self.metadata = json.loads(metadata.read_text())
        if self.metadata.get("classes") != CLASSES or not self.metadata.get("trained_for_pcb"):
            raise ModelUnavailable("Model metadata is not for the supported six PCB defect classes")
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != self.metadata.get("sha256"):
            raise ModelUnavailable("Model checksum differs from calibrated artifact")
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(4)
        self.model = YOLO(str(weights))
        if list(self.model.names.values()) != CLASSES:
            raise ModelUnavailable("Checkpoint class mapping does not match the PCB class mapping")
        self.version = f"yolo-pcb-{digest[:12]}"
        self.threshold = float(self.metadata["confidence_threshold"])
        if not 0 < self.threshold < 1:
            raise ModelUnavailable("Invalid calibrated confidence threshold")
        self.imgsz = int(self.metadata.get("imgsz", 640))
        self.class_thresholds = [
            float(t) for t in self.metadata.get("class_thresholds", [self.threshold] * len(CLASSES))
        ]
        if len(self.class_thresholds) != len(CLASSES) or not all(
            np.isfinite(t) and 0 < t <= 1 for t in self.class_thresholds
        ):
            raise ModelUnavailable("Invalid class-specific confidence thresholds")
        self.verifier = None
        if self.metadata.get("verifier"):
            from core.verification import load_verifier

            try:
                self.verifier = load_verifier(directory, self.metadata["verifier"])
            except (ValueError, OSError) as exc:
                raise ModelUnavailable(str(exc)) from exc
            weight = self.metadata["verifier"].get("detector_weight", 0.5)
            if not isinstance(weight, (float, int)) or not np.isfinite(weight) or not 0 <= weight <= 1:
                raise ModelUnavailable("Invalid verifier detector score weight")
            boost = self.metadata["verifier"].get("high_verifier_boost")
            if boost is not None:
                if (
                    not isinstance(boost, dict)
                    or not boost.get("class_ids")
                    or any(type(c) is not int or c not in range(6) for c in boost["class_ids"])
                ):
                    raise ModelUnavailable("Invalid high-verifier class subset")
                if any(
                    not isinstance(boost.get(k), (float, int))
                    or not np.isfinite(boost[k])
                    or not 0 < boost[k] <= 1
                    for k in ["min_verifier_score", "detector_weight"]
                ):
                    raise ModelUnavailable("Invalid high-verifier scoring parameters")
        fingerprint = {
            "imgsz": self.imgsz,
            "thresholds": self.class_thresholds,
            "verifier": self.metadata.get("verifier", {}).get("sha256"),
        }
        if "detector_weight" in self.metadata.get("verifier", {}):
            fingerprint["verifier_detector_weight"] = self.metadata["verifier"]["detector_weight"]
        if "high_verifier_boost" in self.metadata.get("verifier", {}):
            fingerprint["high_verifier_boost"] = self.metadata["verifier"]["high_verifier_boost"]
        self.supported_classes = self.metadata.get("supported_class_ids", list(range(len(CLASSES))))
        if not self.supported_classes or any(
            type(i) is not int or i not in range(len(CLASSES)) for i in self.supported_classes
        ):
            raise ModelUnavailable("Invalid supported class subset")
        if "supported_class_ids" in self.metadata:
            fingerprint["supported_class_ids"] = self.supported_classes
            fingerprint["input_domain"] = self.metadata.get("input_domain")
        self.version += (
            "-p" + hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:8]
        )
        self.lock = threading.Lock()

    def predict(self, image, *, raw=False):
        with self.lock:
            floor = self.metadata.get("verifier", {}).get("proposal_confidence", min(self.class_thresholds))
            if raw:
                floor = min(floor, 0.05)
            result = self.model.predict(
                image[:, :, ::-1],
                imgsz=self.imgsz,
                conf=floor,
                device="cpu",
                verbose=False,
                max_det=300,
            )[0]
            predictions = [
                {
                    "class_id": int(box.cls.item()),
                    "class_name": CLASSES[int(box.cls.item())],
                    "confidence": float(box.conf.item()),
                    "box": [round(float(x), 2) for x in box.xyxy[0].tolist()],
                }
                for box in result.boxes
            ]
            if self.verifier is not None:
                from core.verification import verify_predictions

                predictions = verify_predictions(
                    self.verifier,
                    image,
                    predictions,
                    detector_weight=self.metadata["verifier"].get("detector_weight", 0.5),
                    high_verifier_boost=self.metadata["verifier"].get("high_verifier_boost"),
                )
            predictions = [p for p in predictions if p["class_id"] in self.supported_classes]
            return predictions if raw else filter_predictions(predictions, self.class_thresholds)
