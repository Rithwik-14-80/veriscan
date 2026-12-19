"""FastAPI backend for spatial multi-signal Deepfake & AI-Edit Detection."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import io
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from database import ScanRecord, User, get_db, init_db
from forensics import (
    compute_frequency_spectrum,
    encode_rgb_jpeg_base64,
    extract_video_frames,
    generate_ela_heatmap_base64,
)
from routers.auth_routes import router as auth_router
from routers.scan_routes import router as scan_router
from routers.user_routes import router as user_router
from services.auth import (
    check_burst_ip_rate_limit,
    check_extension_ip_rate_limit,
    check_scan_rate_limit,
    check_stream_ip_rate_limit,
    get_current_user,
    init_firebase,
)
from services.detector import (
    DETECTOR_LOGIC_VERSION,
    DeepfakeDetector,
    ImageValidationError,
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_STREAM_FRAME_BYTES,
    analyze_image_bytes,
    validate_stream_frame_bytes,
)

Image.MAX_IMAGE_PIXELS = 25_000_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("veriscan.main")

IS_PRODUCTION = (
    os.getenv("ENV", "").strip().lower() == "production"
    or bool(os.getenv("MODAL_IMAGE_ID") or os.getenv("MODAL_TASK_ID") or os.getenv("MODAL_ENVIRONMENT"))
)
MAX_VIDEO_BYTES = 25 * 1024 * 1024
MAX_EXTENSION_IMAGE_BYTES = MAX_IMAGE_UPLOAD_BYTES
MAX_VIDEO_DURATION_SECONDS = 15.0
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
MAX_MEDIA_CACHE_ENTRIES = 64


async def _read_upload_limited(file: UploadFile, max_bytes: int, limit_label: str) -> bytes:
    """Stream upload in 1MB chunks and abort with HTTP 413 before exceeding max_bytes."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail=limit_label)
        chunks.append(chunk)
    return b"".join(chunks)

_media_artifact_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
_media_cache_lock = threading.Lock()
_media_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veriscan-media")


def _build_web_media_artifacts(image_rgb: np.ndarray, sha256_hash: str) -> tuple[str, dict[str, Any]]:
    """Compute (or return LRU-cached) ELA PNG heatmap and 2D FFT spectrum for web dashboard scans."""
    with _media_cache_lock:
        cached = _media_artifact_cache.get(sha256_hash)
        if cached is not None:
            _media_artifact_cache.move_to_end(sha256_hash)
            return cached

    heatmap_image = generate_ela_heatmap_base64(image_rgb)
    frequency_spectrum = compute_frequency_spectrum(image_rgb)
    with _media_cache_lock:
        _media_artifact_cache[sha256_hash] = (heatmap_image, frequency_spectrum)
        _media_artifact_cache.move_to_end(sha256_hash)
        if len(_media_artifact_cache) > MAX_MEDIA_CACHE_ENTRIES:
            _media_artifact_cache.popitem(last=False)
    return heatmap_image, frequency_spectrum


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Firebase Admin, SQLite tables, and load detection models once at startup."""
    init_firebase()
    init_db()
    app.state.detector = DeepfakeDetector()
    yield


def _parse_allowed_origins() -> list[str]:
    """Read CORS origins, locking production to verified HTTPS origins and Chrome extensions."""
    origins: list[str] = ["https://veriscan-omega.vercel.app"]
    raw = os.getenv("ALLOWED_ORIGINS", "" if IS_PRODUCTION else "http://localhost:5173")
    for item in raw.split(","):
        cleaned = item.strip().rstrip("/")
        if not cleaned or cleaned == "*":
            continue
        lowered = cleaned.lower()
        if IS_PRODUCTION and ("localhost" in lowered or "127.0.0.1" in lowered):
            continue
        if cleaned not in origins:
            origins.append(cleaned)
    if not IS_PRODUCTION:
        for local_origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            if local_origin not in origins:
                origins.append(local_origin)
    return origins


app = FastAPI(
    title="Deepfake Image & Video Detection API",
    version="4.1.0",
    lifespan=lifespan,
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a generic 500 response without leaking stack traces, paths, or SQL details."""
    logger.exception("Unhandled server error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred."},
    )


app.include_router(auth_router)
app.include_router(scan_router)
app.include_router(user_router)


@app.get("/health")
def root_health_check() -> dict[str, Any]:
    """Service liveness and loaded model metadata (safe public fields only)."""
    detector = getattr(app.state, "detector", None)
    if detector is None:
        return {
            "status": "ok",
            "model_ready": False,
            "logic_version": DETECTOR_LOGIC_VERSION,
            "primary_model": None,
            "fallback_active": False,
            "face_detector_active": False,
            "face_detector_backend": "none",
        }
    face_active, face_backend = (
        detector.get_face_detector_status()
        if hasattr(detector, "get_face_detector_status")
        else (True, "unknown")
    )
    return {
        "status": "ok",
        "model_ready": True,
        "logic_version": DETECTOR_LOGIC_VERSION,
        "primary_model": getattr(detector, "primary_model_id", None),
        "fallback_active": bool(getattr(detector, "fallback_active", False)),
        "face_detector_active": face_active,
        "face_detector_backend": face_backend,
    }


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Public health check returning only service status and model readiness."""
    model_ready = getattr(app.state, "detector", None) is not None
    return {"status": "ok", "model_ready": model_ready}


def _video_verdict_from_score(score: float) -> tuple[str, str, str]:
    """Map peak video frame score to v3.3.0 42/58 verdict, tier, and manipulation scope."""
    if score >= 58.0:
        return "Likely AI-Generated", "ai", "Temporal AI / Deepfake Video"
    if score >= 42.0:
        return "Uncertain / Needs Review", "uncertain", "None Confirmed"
    return "Likely Authentic", "authentic", "None Detected"


@app.post("/api/analyze-image")
@app.post("/api/v1/analyze")
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Inspect raw bytes, run unified pipeline with visuals, and store authenticated user scan."""
    check_burst_ip_rate_limit(request)
    check_scan_rate_limit(current_user.uid, request=request)
    started = time.perf_counter()
    raw_bytes = await _read_upload_limited(
        file,
        MAX_IMAGE_UPLOAD_BYTES,
        "Image exceeds the 10 MB maximum size limit.",
    )
    filename = file.filename or "uploaded_image"

    try:
        analysis = analyze_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=True,
            detector=app.state.detector,
            visual_fn=_build_web_media_artifacts,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    processing_ms = round((time.perf_counter() - started) * 1000.0, 1)
    file_details = analysis["file_details"]
    sha256_hash = file_details["sha256_hash"]

    scan_record = ScanRecord(
        user_id=current_user.uid,
        filename=filename,
        media_type="image",
        verdict=analysis["verdict"],
        synthetic_probability=analysis["synthetic_probability"],
        manipulation_type=analysis["manipulation_type"],
        sha256=sha256_hash,
    )
    db.add(scan_record)
    db.commit()
    db.refresh(scan_record)

    return {
        "scan_id": scan_record.id,
        "verdict": analysis["verdict"],
        "verdict_tier": analysis["verdict_tier"],
        "synthetic_probability": analysis["synthetic_probability"],
        "manipulation_type": analysis["manipulation_type"],
        "manipulation_scope": analysis["manipulation_scope"],
        "logic_version": analysis["logic_version"],
        "backend_env": analysis["backend_env"],
        "technical_details": analysis["technical_details"],
        "signal_breakdown": analysis["signal_breakdown"],
        "forensic_summary": analysis.get("forensic_summary"),
        "simple_checks": analysis.get("simple_checks", []),
        "provenance": analysis["provenance"],
        "heatmap_image": analysis["heatmap_image"],
        "frequency_spectrum": analysis["frequency_spectrum"],
        "ela_heatmap": analysis.get("ela_heatmap", analysis["heatmap_image"]),
        "fft_plot": analysis.get("fft_plot", analysis["frequency_spectrum"]),
        "file_details": file_details,
        "processing_ms": processing_ms,
    }


@app.post("/api/v1/extension/analyze")
async def analyze_extension_image(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Public rate-limited endpoint sharing the identical analyze_image_bytes pipeline (include_visuals=False)."""
    check_burst_ip_rate_limit(request)
    check_extension_ip_rate_limit(request)
    started = time.perf_counter()

    raw_bytes = await _read_upload_limited(
        file,
        MAX_EXTENSION_IMAGE_BYTES,
        "Image exceeds the 10 MB maximum size limit.",
    )
    filename = file.filename or "web_image.jpg"

    try:
        analysis = analyze_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=False,
            detector=app.state.detector,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    processing_ms = round((time.perf_counter() - started) * 1000.0, 1)
    forensic_summary = analysis.get("forensic_summary") or {}
    signal_breakdown = analysis.get("signal_breakdown") or {}

    return {
        "verdict": analysis["verdict"],
        "verdict_tier": analysis["verdict_tier"],
        "synthetic_probability": analysis["synthetic_probability"],
        "manipulation_scope": analysis["manipulation_scope"],
        "manipulation_type": analysis["manipulation_type"],
        "logic_version": analysis["logic_version"],
        "backend_env": analysis["backend_env"],
        "technical_details": analysis["technical_details"],
        "forensic_summary": forensic_summary,
        "simple_checks": analysis.get("simple_checks", []),
        "zone_breakdown": forensic_summary.get("zone_breakdown", []),
        "face_score": signal_breakdown.get("face_synthetic_score", 0.0),
        "background_score": signal_breakdown.get("background_synthetic_score", 0.0),
        "ela_heatmap": None,
        "fft_plot": None,
        "processing_ms": processing_ms,
        "signal_breakdown": signal_breakdown,
        "provenance": analysis["provenance"],
        "file_details": analysis["file_details"],
    }


@app.post("/api/v1/stream/analyze-frame")
async def analyze_stream_frame(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Ephemeral in-memory live video-call frame analysis (<=2MB, 45 req/min per IP, zero storage)."""
    check_stream_ip_rate_limit(request)
    raw_bytes = await _read_upload_limited(
        file,
        MAX_STREAM_FRAME_BYTES,
        "Stream frame exceeds the 2 MB maximum size limit.",
    )
    try:
        pil_image = validate_stream_frame_bytes(raw_bytes)
        return await run_in_threadpool(app.state.detector.analyze_video_frame, pil_image)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except Exception as exc:
        logger.warning("Stream frame analysis failed safely.")
        raise HTTPException(
            status_code=500,
            detail="Unable to analyze stream frame.",
        ) from exc


@app.post("/api/analyze-video")
async def analyze_video(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Analyze up to 10 evenly spaced frames from a short video (<=25 MB, <=15s) and store user scan."""
    check_scan_rate_limit(current_user.uid, request=request)
    started = time.perf_counter()
    filename = file.filename or "uploaded_video.mp4"
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: .mp4, .mov, .webm.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    if len(raw_bytes) > MAX_VIDEO_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Video file is {size_mb:.2f} MB, which exceeds the 25 MB maximum size limit.",
        )

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext or ".mp4") as tmp:
            tmp.write(raw_bytes)
            temp_path = tmp.name

        video_data = extract_video_frames(
            temp_path,
            max_frames=10,
            max_duration_seconds=MAX_VIDEO_DURATION_SECONDS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    detector: DeepfakeDetector = app.state.detector
    analyzed_frames: list[dict[str, Any]] = []
    peak_signals: dict[str, Any] | None = None
    peak_frame_rgb: np.ndarray | None = None
    peak_score = -1.0

    frame_pils = [Image.fromarray(frame["image_rgb"]) for frame in video_data["frames"]]
    if hasattr(detector, "score_frames_batched"):
        batch_scores = detector.score_frames_batched(frame_pils, label_prefix=filename)
    else:
        batch_scores = [
            detector.score_single_image(pil, tag=f"{filename}:f{idx}")
            for idx, pil in enumerate(frame_pils)
        ]

    for idx, (frame, frame_scores) in enumerate(zip(video_data["frames"], batch_scores)):
        image_rgb = frame["image_rgb"]
        heatmap = generate_ela_heatmap_base64(image_rgb)
        thumbnail = encode_rgb_jpeg_base64(image_rgb)
        spectrum = compute_frequency_spectrum(image_rgb)

        if frame_scores["score"] > peak_score:
            peak_score = frame_scores["score"]
            peak_signals = frame_scores
            peak_frame_rgb = image_rgb

        analyzed_frames.append(
            {
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "timestamp_seconds": frame["timestamp_seconds"],
                "score": frame_scores["score"],
                "siglip_score": frame_scores["siglip_score"],
                "ai_detector_score": frame_scores["ai_detector_score"],
                "vit_ai_score": frame_scores["vit_ai_score"],
                "thumbnail": thumbnail,
                "heatmap": heatmap,
                "frequency_spectrum": spectrum,
            }
        )

    scores = [item["score"] for item in analyzed_frames]
    average_fake_score = round(sum(scores) / len(scores), 2)
    highest_fake_score = round(max(scores), 2)

    video_prov = {
        "provenance_status": "Video Container (No C2PA Check)",
        "provenance_ai_detected": False,
        "provenance_scope": "none",
        "source_tool": None,
        "status_label": "Video Container (No C2PA Check)",
    }

    peak_spatial = None
    if peak_frame_rgb is not None:
        peak_spatial = detector.analyze_image_spatial(
            rgb_pil=Image.fromarray(peak_frame_rgb),
            image_rgb=peak_frame_rgb,
            provenance=video_prov,
            label=f"{filename}:peak_frame",
            is_video=True,
        )

    if peak_spatial is not None:
        verdict = peak_spatial["verdict"]
        verdict_tier = peak_spatial.get("verdict_tier", "authentic")
        manipulation_type = peak_spatial["manipulation_type"]
        # Reconcile temporal peak frame score with spatial verdict when frame-level signal is strong.
        if verdict in ("Likely Authentic", "Authentic") and highest_fake_score >= 58.0:
            verdict, verdict_tier, manipulation_type = _video_verdict_from_score(highest_fake_score)
            overall_prob = highest_fake_score
        elif verdict in ("Likely Authentic", "Authentic"):
            overall_prob = round(min(41.0, max(peak_spatial["synthetic_probability"], average_fake_score)), 2)
        else:
            overall_prob = round(max(peak_spatial["synthetic_probability"], highest_fake_score), 2)
    else:
        verdict, verdict_tier, manipulation_type = _video_verdict_from_score(highest_fake_score)
        overall_prob = highest_fake_score

    file_details = {
        "filename": filename,
        "resolution": f"{video_data['width']}x{video_data['height']}",
        "width": video_data["width"],
        "height": video_data["height"],
        "format": ext.lstrip(".").upper() if ext else "MP4",
        "file_size_bytes": len(raw_bytes),
        "sha256_hash": hashlib.sha256(raw_bytes).hexdigest(),
        "exif_info": {
            "DurationSeconds": video_data["duration_seconds"],
            "FrameRateFPS": video_data["fps"],
            "TotalStreamFrames": video_data["total_frames"],
            "AnalyzedFrames": len(analyzed_frames),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if peak_spatial is not None:
        signal_breakdown = dict(peak_spatial["signal_breakdown"])
        signal_breakdown["provenance_status"] = "Video Container (No C2PA Check)"
        signal_breakdown["manipulation_type"] = manipulation_type
        forensic_summary = peak_spatial.get("forensic_summary")
        simple_checks = peak_spatial.get("simple_checks", [])
    else:
        signal_breakdown = {
            "provenance_status": "Video Container (No C2PA Check)",
            "provenance_ai_detected": False,
            "provenance_tool": None,
            "manipulation_type": manipulation_type,
            "face_synthetic_score": highest_fake_score,
            "background_synthetic_score": average_fake_score,
            "global_synthetic_score": highest_fake_score,
            "ai_detector_score": peak_signals["ai_detector_score"] if peak_signals else highest_fake_score,
            "siglip_score": peak_signals["siglip_score"] if peak_signals else highest_fake_score,
            "vit_ai_score": peak_signals["vit_ai_score"] if peak_signals else highest_fake_score,
        }
        forensic_summary = None
        simple_checks = []

    scan_record = ScanRecord(
        user_id=current_user.uid,
        filename=filename,
        media_type="video",
        verdict=verdict,
        synthetic_probability=overall_prob,
        manipulation_type=manipulation_type,
        sha256=file_details["sha256_hash"],
    )
    db.add(scan_record)
    db.commit()
    db.refresh(scan_record)

    return {
        "scan_id": scan_record.id,
        "verdict": verdict,
        "verdict_tier": verdict_tier,
        "average_fake_score": average_fake_score,
        "highest_fake_score": highest_fake_score,
        "synthetic_probability": overall_prob,
        "manipulation_type": manipulation_type,
        "signal_breakdown": signal_breakdown,
        "forensic_summary": forensic_summary,
        "simple_checks": simple_checks,
        "duration_seconds": video_data["duration_seconds"],
        "frames_analyzed": len(analyzed_frames),
        "file_details": file_details,
        "frames": analyzed_frames,
        "processing_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


# Register CORSMiddleware LAST (outermost LIFO layer) so CORS headers attach on 429 and 500 responses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_origin_regex=r"^chrome-extension://[a-zA-Z0-9_-]+$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Confirm-Delete",
        "X-VeriScan-Client",
        "Accept",
        "Origin",
    ],
    max_age=600,
)
