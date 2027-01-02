"""CPU patch verifier: HOG, local appearance and defect type; no template needed at inference."""

import hashlib
import json

import cv2
import numpy as np

SCHEMA = "pcb-numpy-hog32-gray16-class-v1"
SCHEMA_V2 = "pcb-numpy-context-core-quality-v2"
SCHEMA_FEATURES = {SCHEMA: 592, SCHEMA_V2: 1180}
CELL_IDS = np.repeat(np.arange(4), 8)[:, None] * 4 + np.repeat(np.arange(4), 8)[None, :]


def load_verifier(directory, expected):
    import joblib

    path = directory / "verifier.joblib"
    stored = json.loads((directory / "verifier.json").read_text())
    schema = expected.get("schema")
    if schema not in SCHEMA_FEATURES or stored.get("schema") != schema:
        raise ValueError("Unsupported patch verifier feature schema")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected.get("sha256") or digest != stored.get("sha256"):
        raise ValueError("Patch verifier checksum mismatch")
    # Model artifacts are trusted administrator-created files, never inspection uploads.
    classifier = joblib.load(path)
    if classifier.n_features_in_ != SCHEMA_FEATURES[schema] or list(classifier.classes_) != [0, 1]:
        raise ValueError("Incompatible patch verifier")
    classifier.n_jobs = 1
    classifier._chipinspect_schema = schema
    return classifier


def hog_features(small):
    """Unsigned, interpolated 9-bin cell histograms with 2x2-cell L2-Hys blocks."""
    pixels = small.astype(np.float32)
    gx, gy = np.zeros_like(pixels), np.zeros_like(pixels)
    gx[:, 1:-1] = pixels[:, 2:] - pixels[:, :-2]
    gy[1:-1, :] = pixels[2:, :] - pixels[:-2, :]
    magnitude = np.hypot(gx, gy)
    bins = (np.degrees(np.arctan2(gy, gx)) % 180) / 20
    lower = np.floor(bins).astype(int) % 9
    weight = bins - np.floor(bins)
    indices = CELL_IDS * 9
    histogram = (
        np.bincount((indices + lower).ravel(), weights=(magnitude * (1 - weight)).ravel(), minlength=144)
        + np.bincount(
            (indices + (lower + 1) % 9).ravel(), weights=(magnitude * weight).ravel(), minlength=144
        )
    ).reshape(4, 4, 9)
    blocks = np.stack([histogram[y : y + 2, x : x + 2].ravel() for y in range(3) for x in range(3)])
    blocks /= np.sqrt((blocks * blocks).sum(axis=1, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt((blocks * blocks).sum(axis=1, keepdims=True) + 1e-6)
    return blocks.ravel().astype(np.float32)


def patch_features(image, box, label, *, schema=SCHEMA):
    if schema not in SCHEMA_FEATURES:
        raise ValueError("Unsupported patch feature schema")
    x1, y1, x2, y2 = box
    width, height = max(24, (x2 - x1) * 1.8), max(24, (y2 - y1) * 1.8)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left, top = max(0, int(cx - width / 2)), max(0, int(cy - height / 2))
    right, bottom = (
        min(image.shape[1], int(cx + width / 2 + 1)),
        min(image.shape[0], int(cy + height / 2 + 1)),
    )
    if right <= left or bottom <= top or not 0 <= label < 6:
        raise ValueError("Invalid verifier crop or class")
    gray = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    pixels = cv2.resize(small, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255
    one_hot = np.eye(6, dtype=np.float32)[label]
    geometry = [
        min(width / 640, 1),
        min(height / 640, 1),
        min(width / height, 5) / 5,
        float((small < 64).mean()),
        float((small > 192).mean()),
        float(small.std()) / 255,
    ]
    context = np.concatenate([hog_features(small), pixels, one_hot, geometry]).astype(np.float32)
    if schema == SCHEMA:
        return context
    core_left, core_top = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    core_right, core_bottom = min(image.shape[1], int(np.ceil(x2))), min(image.shape[0], int(np.ceil(y2)))
    if core_right <= core_left or core_bottom <= core_top:
        raise ValueError("Invalid verifier core crop")
    core = cv2.cvtColor(image[core_top:core_bottom, core_left:core_right], cv2.COLOR_RGB2GRAY)
    core_small = cv2.resize(core, (32, 32), interpolation=cv2.INTER_AREA)
    core_pixels = cv2.resize(core_small, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255
    actual_width, actual_height = x2 - x1, y2 - y1
    box_geometry = [
        actual_width / image.shape[1],
        actual_height / image.shape[0],
        min(actual_width / max(actual_height, 1e-6), 5) / 5,
        min(actual_width / width, 1),
        min(actual_height / height, 1),
        float(core_small.std()) / 255,
        float((core_small < 64).mean()),
        float((core_small > 192).mean()),
    ]
    return np.concatenate([context, hog_features(core_small), core_pixels, box_geometry]).astype(np.float32)


def verify_predictions(classifier, image, predictions, *, detector_weight=0.5, high_verifier_boost=None):
    if not np.isfinite(detector_weight) or not 0 <= detector_weight <= 1:
        raise ValueError("Detector score weight must be between zero and one")
    if not predictions:
        return []
    schema = getattr(classifier, "_chipinspect_schema", SCHEMA)
    features = np.stack([patch_features(image, p["box"], p["class_id"], schema=schema) for p in predictions])
    probabilities = classifier.predict_proba(features)[:, list(classifier.classes_).index(1)]
    result = [
        {
            **p,
            "detector_confidence": p["confidence"],
            "verifier_score": float(score),
            "confidence": float(np.sqrt(p["confidence"] * score))
            if detector_weight == 0.5
            else float(p["confidence"] ** detector_weight * score ** (1 - detector_weight)),
        }
        for p, score in zip(predictions, probabilities, strict=True)
    ]
    if high_verifier_boost:
        for prediction in result:
            if (
                prediction["class_id"] in high_verifier_boost["class_ids"]
                and prediction["verifier_score"] >= high_verifier_boost["min_verifier_score"]
            ):
                weight = high_verifier_boost["detector_weight"]
                prediction["confidence"] = max(
                    prediction["confidence"],
                    prediction["detector_confidence"] ** weight
                    * prediction["verifier_score"] ** (1 - weight),
                )
    return result
