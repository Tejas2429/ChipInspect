import hashlib
import logging
import threading
import time
import uuid
from datetime import datetime, timezone

from core.images import annotate, decode_image, detector_domain_warnings, quality_warnings
from core.inference import ModelUnavailable, ReferenceDetector, YoloDetector
from core.storage import Store

logger = logging.getLogger(__name__)


class InspectionService:
    def __init__(self, settings):
        self.settings = settings
        self.store = Store(settings.database)
        self.settings.artifacts.mkdir(parents=True, exist_ok=True)
        self.reference = ReferenceDetector()
        self.yolo = None
        self.yolo_error = None
        self.anomaly = None
        self.anomaly_error = None
        self.aoi = None
        self.aoi_error = None
        self.lock = threading.Lock()
        try:
            self.yolo = YoloDetector(settings.model_dir)
        except Exception as exc:
            self.yolo_error = str(exc)
            logger.warning("PCB detector unavailable: %s", exc)
        try:
            self.aoi = YoloDetector(settings.aoi_dir)
            if self.aoi.metadata.get("input_domain") != "dspcbsd-aoi-rgb":
                raise ModelUnavailable("AOI mode requires an AOI-specific model bundle")
            if self.aoi.supported_classes != list(range(5)) or not self.aoi.metadata.get("validation_sweep"):
                raise ModelUnavailable(
                    "AOI class scope and validation operating point must be frozen before serving"
                )
        except Exception as exc:
            self.aoi = None
            self.aoi_error = str(exc)
        try:
            from core.anomaly import PatchBank

            if (settings.anomaly_dir / "metadata.json").exists():
                self.anomaly = PatchBank.load(settings.anomaly_dir)
            else:
                self.anomaly_error = "Fit a normal-image patch bank first; see README"
        except Exception as exc:
            self.anomaly_error = str(exc)
            logger.warning("Anomaly model unavailable: %s", exc)

    def models(self):
        return {
            "reference": {
                "ready": True,
                "version": self.reference.version,
                "requires_reference": True,
                "description": "Class-agnostic aligned-image differences",
            },
            "yolo": {
                "ready": self.yolo is not None,
                "version": self.yolo.version if self.yolo else None,
                "reason": self.yolo_error,
                "threshold": self.yolo.threshold if self.yolo else None,
                "validation_metrics": self.yolo.metadata.get(
                    "operating_metrics",
                    self.yolo.metadata.get("validation_sweep", {}).get(str(self.yolo.threshold), {}),
                )
                if self.yolo
                else {},
                "input_size": self.yolo.imgsz if self.yolo else None,
                "class_thresholds": self.yolo.class_thresholds if self.yolo else None,
                "patch_verifier": self.yolo.verifier is not None if self.yolo else False,
            },
            "anomaly": {
                "ready": self.anomaly is not None,
                "reason": self.anomaly_error,
                "experimental": True,
                "version": self.anomaly.version if self.anomaly else None,
            },
            "aoi": {
                "ready": self.aoi is not None,
                "reason": self.aoi_error,
                "experimental": True,
                "version": self.aoi.version if self.aoi else None,
                "supported_classes": [self.aoi.metadata["classes"][i] for i in self.aoi.supported_classes]
                if self.aoi
                else [],
                "validation_metrics": self.aoi.metadata.get("operating_metrics", {}) if self.aoi else {},
                "clean_board_false_alarm_rate": None,
                "requires_review": True,
                "patch_verifier": self.aoi.verifier is not None if self.aoi else False,
                "input_size": self.aoi.imgsz if self.aoi else None,
            },
        }

    def inspect(self, data, filename, mode, reference_data=None):
        started = time.perf_counter()
        image = decode_image(data, self.settings.max_upload_bytes, self.settings.max_pixels)
        warnings = (
            quality_warnings(image)
            if mode != "anomaly"
            else ["Experimental anomaly model: manual review required; see the held-out anomaly benchmark"]
        )
        if mode == "aoi":
            warnings = [
                "AOI research model covers five shared classes only; unsupported defect types and unverified clean-board performance require manual review"
            ]
        heatmap, anomaly_score, threshold = None, None, None
        inference_started = time.perf_counter()
        if mode == "reference":
            reference = (
                decode_image(reference_data, self.settings.max_upload_bytes, self.settings.max_pixels)
                if reference_data
                else None
            )
            detections = self.reference.predict(image, reference)
            version = self.reference.version
            threshold = {"difference_intensity": 32, "min_area": 8}
        elif mode == "yolo":
            if not self.yolo:
                raise ModelUnavailable(self.yolo_error)
            warnings.extend(detector_domain_warnings(image))
            detections = self.yolo.predict(image)
            version = self.yolo.version
            threshold = {"confidence": self.yolo.threshold}
            if "class_thresholds" in self.yolo.metadata:
                threshold["class_confidence"] = dict(
                    zip(self.yolo.metadata["classes"], self.yolo.class_thresholds, strict=True)
                )
            if self.yolo.verifier is not None:
                threshold["score_rule"] = self.yolo.metadata["verifier"]["score_rule"]
        elif mode == "aoi":
            if not self.aoi:
                raise ModelUnavailable(self.aoi_error)
            detections = self.aoi.predict(image)
            version = self.aoi.version
            threshold = {
                "class_confidence": dict(
                    zip(self.aoi.metadata["classes"], self.aoi.class_thresholds, strict=True)
                )
            }
            if self.aoi.verifier is not None:
                threshold["score_rule"] = self.aoi.metadata["verifier"]["score_rule"]
        elif mode == "anomaly":
            if not self.anomaly:
                raise ModelUnavailable(self.anomaly_error)
            with self.lock:
                anomaly_score, heatmap, detections = self.anomaly.predict(image)
            version = self.anomaly.version
            threshold = {"anomaly": self.anomaly.threshold}
        else:
            raise ValueError("Unsupported inspection mode")
        inference_ms = (time.perf_counter() - inference_started) * 1000
        outcome = (
            "review_required" if warnings else ("defect_detected" if detections else "no_defect_detected")
        )
        inspection_id = str(uuid.uuid4())
        directory = self.settings.artifacts / "inspections" / inspection_id
        directory.mkdir(parents=True)
        try:
            (directory / "original.png").write_bytes(annotate(image, []))
            (directory / "annotated.png").write_bytes(annotate(image, detections, heatmap))
            if reference_data:
                (directory / "reference.bin").write_bytes(reference_data)
            result = {
                "id": inspection_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "filename": filename.replace("\\", "/").rsplit("/", 1)[-1][:200],
                "mode": mode,
                "outcome": outcome,
                "model_version": version,
                "class_mapping_version": "dspcbsd-common5-v1" if mode == "aoi" else "deeppcb-v1",
                "thresholds": threshold,
                "sha256": hashlib.sha256(data).hexdigest(),
                "reference_sha256": hashlib.sha256(reference_data).hexdigest() if reference_data else None,
                "width": image.shape[1],
                "height": image.shape[0],
                "detections": detections,
                "warnings": warnings,
                "anomaly_score": anomaly_score,
                "inference_ms": round(inference_ms, 3),
                "processing_ms": round((time.perf_counter() - started) * 1000, 3),
                "notice": "Research prototype. No detected defect does not certify a defect-free product.",
                "original_url": f"/inspections/{inspection_id}/image?kind=original",
                "annotated_url": f"/inspections/{inspection_id}/image?kind=annotated",
            }
            self.store.add(result)
        except Exception:
            import shutil

            shutil.rmtree(directory)
            raise
        return {**result, "review": None}
