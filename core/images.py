import io
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError


class ImageError(ValueError):
    pass


def decode_image(data: bytes, max_bytes: int = 8 * 1024 * 1024, max_pixels: int = 12_000_000) -> np.ndarray:
    if not data or len(data) > max_bytes:
        raise ImageError("Image is empty or exceeds the 8 MiB upload limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "BMP"}:
                    raise ImageError("Only PNG, JPEG and BMP images are supported")
                if image.width * image.height > max_pixels or min(image.size) < 32:
                    raise ImageError("Image dimensions must be at least 32 pixels and at most 12 megapixels")
                image.load()
                return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ImageError("Image cannot be decoded safely") from exc


def quality_warnings(image: np.ndarray) -> list[str]:
    messages = []
    # Bound temporary allocations even for an accepted 12 MP upload.
    sample = image[:: max(1, image.shape[0] // 256), :: max(1, image.shape[1] // 256)].astype(np.float32)
    if float(sample.std()) < 8:
        messages.append("Very low contrast: inspection needs human review")
    if float(np.abs(sample - sample[:, :, :1]).mean()) > 15:
        messages.append("Color imagery differs from the binarized PCB training scans")
    return messages


def detector_domain_warnings(image: np.ndarray) -> list[str]:
    """Conservative input checks, not a learned out-of-distribution detector."""
    messages = []
    if image.shape[:2] != (640, 640):
        messages.append(
            "Image dimensions differ from the 640 x 640 PCB training scans: manual review required"
        )
    sample = image[:: max(1, image.shape[0] // 256), :: max(1, image.shape[1] // 256)]
    gray = sample.mean(axis=2)
    if float(((gray <= 32) | (gray >= 223)).mean()) < 0.85:
        messages.append("Image tones differ from binarized PCB training scans: manual review required")
    return messages


def png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def annotate(image: np.ndarray, detections: list[dict], heatmap: np.ndarray | None = None) -> bytes:
    if heatmap is not None:
        import cv2

        resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        colors = cv2.applyColorMap(np.uint8(np.clip(resized, 0, 1) * 255), cv2.COLORMAP_TURBO)
        image = np.uint8(0.65 * image + 0.35 * colors[:, :, ::-1])
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle([x1, y1, x2, y2], outline="#ff654d", width=3)
        text = detection["class_name"]
        if detection.get("confidence") is not None:
            text += f" {detection['confidence']:.2f}"
        draw.text((x1, max(0, y1 - 13)), text, fill="#ff654d", stroke_width=1, stroke_fill="black")
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()
