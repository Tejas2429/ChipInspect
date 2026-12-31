import csv
import hashlib
import io
import json
import logging
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, FiniteFloat, model_validator

from core.config import Settings
from core.dataset import CLASSES
from core.images import ImageError
from core.inference import ModelUnavailable
from core.labels import curated_coco
from core.service import InspectionService

Mode = Literal["yolo", "reference", "anomaly", "aoi"]
Outcome = Literal["defect_detected", "no_defect_detected", "review_required"]
logger = logging.getLogger(__name__)


class CorrectedDetection(BaseModel):
    class_name: Literal[
        "open",
        "short",
        "mousebite",
        "spur",
        "spurious_copper",
        "pin_hole",
        "difference",
        "anomaly",
        "hole_breakout",
        "conductor_scratch",
        "conductor_foreign_object",
        "base_material_foreign_object",
    ]
    box: list[FiniteFloat] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def valid_box(self):
        x1, y1, x2, y2 = self.box
        if not 0 <= x1 < x2 or not 0 <= y1 < y2:
            raise ValueError("Box must have positive area and nonnegative coordinates")
        return self


class Review(BaseModel):
    verdict: Literal["confirmed", "false_positive", "missed_defect", "uncertain"]
    notes: str = Field(default="", max_length=2000)
    corrected_detections: list[CorrectedDetection] = Field(default_factory=list, max_length=300)
    reviewer: str = Field(default="local-user", min_length=1, max_length=100)
    clean_status: Literal["unknown", "verified_clean", "defective"] = "unknown"
    labels_complete: bool = False
    board_id: str = Field(default="", max_length=100)
    capture_session: str = Field(default="", max_length=100)

    @model_validator(mode="after")
    def complete_labels(self):
        if not self.reviewer.strip():
            raise ValueError("Reviewer must not be blank")
        if self.clean_status == "verified_clean" and (self.corrected_detections or not self.labels_complete):
            raise ValueError("Verified clean requires explicit complete labels and no defect boxes")
        if self.labels_complete and (
            self.verdict == "uncertain"
            or self.clean_status == "unknown"
            or (self.clean_status == "defective" and not self.corrected_detections)
        ):
            raise ValueError(
                "Complete labels require a non-uncertain clean/defective decision and complete boxes"
            )
        return self


def create_app(settings: Settings | None = None):
    settings = settings or Settings()
    registry = CollectorRegistry()
    request_count = Counter(
        "chipinspect_http_requests_total", "HTTP requests", ["route", "method", "status"], registry=registry
    )
    request_latency = Histogram(
        "chipinspect_http_duration_seconds",
        "HTTP duration",
        ["route"],
        registry=registry,
        buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
    )
    inspection_count = Counter(
        "chipinspect_inspections_total",
        "Saved predictions, not ground truth yield",
        ["mode", "outcome"],
        registry=registry,
    )
    defect_count = Counter(
        "chipinspect_defects_total", "Predicted defects", ["mode", "class_name"], registry=registry
    )
    inference_latency = Histogram(
        "chipinspect_inference_seconds", "Model inference duration", ["mode"], registry=registry
    )
    model_ready = Gauge("chipinspect_model_ready", "Whether model is loaded", ["mode"], registry=registry)

    @asynccontextmanager
    async def lifespan(api):
        api.state.service = await run_in_threadpool(InspectionService, settings)
        for mode, model in api.state.service.models().items():
            model_ready.labels(mode).set(int(model["ready"]))
        yield

    api = FastAPI(
        title="ChipInspect",
        version="0.1.0",
        lifespan=lifespan,
        description="Local research inspection API. No paid service required.",
    )
    api.state.settings = settings

    @api.middleware("http")
    async def measure(request: Request, call_next):
        length = request.headers.get("content-length")
        try:
            if length and int(length) > settings.max_batch_bytes + 2 * 1024 * 1024:
                return JSONResponse({"detail": "Request exceeds the upload limit"}, status_code=413)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            request_count.labels(route, request.method, str(status)).inc()
            request_latency.labels(route).observe(time.perf_counter() - start)

    def service():
        return api.state.service

    def get_record(inspection_id):
        record = service().store.get(inspection_id)
        if record is None:
            raise HTTPException(404, "Inspection not found")
        return record

    async def read_upload(upload):
        if upload is None:
            return None
        try:
            data = await upload.read(settings.max_upload_bytes + 1)
        finally:
            await upload.close()
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "Each image must be no larger than 8 MiB")
        return data

    def perform(data, filename, mode, reference):
        try:
            result = service().inspect(data, filename or "upload", mode, reference)
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except (ImageError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        inspection_count.labels(mode, result["outcome"]).inc()
        inference_latency.labels(mode).observe(result["inference_ms"] / 1000)
        for detection in result["detections"]:
            defect_count.labels(mode, detection["class_name"]).inc()
        return result

    @api.get("/health")
    def health():
        return {"status": "ok", "version": "0.1.0"}

    @api.get("/models")
    def models():
        return {
            "models": service().models(),
            "classes": CLASSES,
            "notice": "Results are predictions. Human review is required before production use.",
        }

    @api.get("/ready")
    def ready(mode: Mode = "yolo"):
        state = service().models()[mode]
        return JSONResponse({"mode": mode, **state}, status_code=200 if state["ready"] else 503)

    @api.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @api.post("/inspect", status_code=201)
    async def inspect(
        file: UploadFile = File(...), mode: Mode = Form("yolo"), reference: UploadFile | None = File(None)
    ):
        data = await read_upload(file)
        reference_data = await read_upload(reference)
        return await run_in_threadpool(perform, data, file.filename, mode, reference_data)

    @api.post("/inspect/batch")
    async def batch(
        files: list[UploadFile] = File(...),
        mode: Mode = Form("yolo"),
        reference: UploadFile | None = File(None),
    ):
        if not 1 <= len(files) <= settings.max_batch:
            raise HTTPException(422, f"Batch must contain between 1 and {settings.max_batch} images")
        reference_data = await read_upload(reference)
        uploads = [(file.filename, await read_upload(file)) for file in files]
        if sum(len(data) for _, data in uploads) + len(reference_data or b"") > settings.max_batch_bytes:
            raise HTTPException(413, "Batch image data exceeds 32 MiB")
        if not service().models()[mode]["ready"]:
            raise HTTPException(503, service().models()[mode].get("reason"))
        items = []
        for filename, data in uploads:
            try:
                result = await run_in_threadpool(perform, data, filename, mode, reference_data)
                items.append({"filename": filename, "ok": True, "result": result})
            except HTTPException as exc:
                items.append(
                    {"filename": filename, "ok": False, "status": exc.status_code, "error": exc.detail}
                )
        return {
            "items": items,
            "succeeded": sum(item["ok"] for item in items),
            "failed": sum(not item["ok"] for item in items),
        }

    @api.get("/inspections")
    def history(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        outcome: Outcome | None = None,
        mode: Mode | None = None,
        class_name: str | None = Query(None, max_length=32),
    ):
        return service().store.list(limit, offset, outcome, mode, class_name)

    @api.get("/exports/{format}")
    def export(format: Literal["json", "csv"], outcome: Outcome | None = None, mode: Mode | None = None):
        records = service().store.list(10000, outcome=outcome, mode=mode)
        if format == "json":
            return Response(
                json.dumps(records, indent=2),
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="inspections.json"'},
            )
        buffer = io.StringIO(newline="")
        fields = [
            "id",
            "created_at",
            "filename",
            "mode",
            "outcome",
            "model_version",
            "detection_count",
            "processing_ms",
            "review_verdict",
        ]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for record in records["items"]:
            row = {field: record.get(field) for field in fields}
            row["detection_count"] = len(record["detections"])
            row["review_verdict"] = (record.get("review") or {}).get("verdict", "")
            if row["filename"].lstrip().startswith(("=", "+", "-", "@")):
                row["filename"] = "'" + row["filename"]
            writer.writerow(row)
        return Response(
            buffer.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="inspections.csv"',
                "X-Total-Records": str(records["total"]),
                "X-Export-Limit": "10000",
            },
        )

    @api.get("/inspections/{inspection_id}")
    def detail(inspection_id: str):
        return get_record(inspection_id)

    @api.get("/inspections/{inspection_id}/reviews")
    def review_history(inspection_id: str, limit: int = Query(100, ge=1, le=500)):
        get_record(inspection_id)
        return {"items": service().store.reviews(inspection_id, limit)}

    @api.get("/labels/export")
    def export_labels(
        mode: Mode | None = None,
        include_images: bool = False,
        limit: int = Query(1000, ge=1, le=5000),
        offset: int = Query(0, ge=0),
    ):
        records = service().store.list(10000, mode=mode)
        snapshot = service().store.label_snapshot(limit, mode, offset)
        labels = curated_coco(snapshot)
        labels["info"]["records_examined"] = len(snapshot)
        labels["info"]["total_records"] = records["total"]
        labels["info"]["export_limit"] = limit
        labels["info"]["offset"] = offset
        if not include_images:
            encoded = json.dumps(labels)
            if len(encoded.encode()) > 64 * 1024 * 1024:
                raise HTTPException(413, "Label JSON exceeds 64 MiB; reduce limit and use offset")
            return Response(
                encoded,
                media_type="application/json",
                headers={"Content-Disposition": 'attachment; filename="reviewed-labels.coco.json"'},
            )
        buffer = io.BytesIO()
        # Keep a bounded downloadable package; metadata-only export is always available.
        paths, total = [], 0
        for image in labels["images"]:
            path = settings.artifacts / "inspections" / image["inspection_id"] / "original.png"
            if not path.is_file():
                raise HTTPException(409, "A reviewed image artifact is missing")
            total += path.stat().st_size
            if total > 64 * 1024 * 1024:
                raise HTTPException(
                    413, "Reviewed image package exceeds 64 MiB; export metadata or filter by mode"
                )
            paths.append((image, path))
        for image, path in paths:
            image["export_image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        encoded = json.dumps(labels, indent=2)
        if total + len(encoded.encode()) > 64 * 1024 * 1024:
            raise HTTPException(413, "Label package exceeds 64 MiB; reduce limit and use offset")
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for image, path in paths:
                archive.write(path, image["file_name"])
            archive.writestr("annotations.coco.json", encoded)
        return Response(
            buffer.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="reviewed-labels.zip"'},
        )

    @api.get("/inspections/{inspection_id}/image")
    def image(inspection_id: str, kind: Literal["original", "annotated"] = "annotated"):
        record = get_record(inspection_id)
        path = settings.artifacts / "inspections" / record["id"] / (kind + ".png")
        if not path.is_file():
            raise HTTPException(404, "Inspection image is missing")
        return FileResponse(path, media_type="image/png")

    @api.post("/inspections/{inspection_id}/review")
    def review(inspection_id: str, body: Review):
        record = get_record(inspection_id)
        for detection in body.corrected_detections:
            if detection.box[2] > record["width"] or detection.box[3] > record["height"]:
                raise HTTPException(422, "Corrected box extends outside the image")
        value = {**body.model_dump(), "reviewed_at": datetime.now(timezone.utc).isoformat()}
        service().store.review(inspection_id, value)
        return get_record(inspection_id)

    return api


app = create_app()
