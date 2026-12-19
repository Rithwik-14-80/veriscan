"""VeriScan v3.3.0 2-Stage Waterfall Detector (Smaug-AI + Dual-Face Specialist + Stage 2 Promotion)."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request
from typing import Any, Callable

import cv2
from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from raiw_source_classify import SourceClassifier
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from forensics import (
    compute_frequency_spectrum,
    compute_perimeter_forensics,
    extract_file_details,
    generate_ela_heatmap_base64,
)
from services.metadata import inspect_raw_provenance, scan_pil_exif_for_ai

Image.MAX_IMAGE_PIXELS = 25_000_000

logger = logging.getLogger("veriscan.detector")

DETECTOR_LOGIC_VERSION = "3.3.0"
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_STREAM_FRAME_BYTES = 2 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_ANALYSIS_LONG_SIDE = 1024
MAX_CACHE_ENTRIES = 64

PRIMARY_SMAUG_MODEL_ID = "abacusai/Smaug-AI-Image-Detector"
FALLBACK_MODEL_A_ID = "Ateeqq/ai-vs-human-image-detector"
SECONDARY_MODEL_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"
FACE_V2_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
FACE_V1_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
RAIW_MODEL_ID = "wiltodelta/raiw-source-classify"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


class ImageValidationError(Exception):
    """Typed upload validation error mapping cleanly to HTTP 400/413."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _resolve_backend_env() -> str:
    """Identify whether inference is running on Modal cloud or local FastAPI."""
    env_mode = os.getenv("ENV", "").strip().lower()
    if (
        env_mode == "production"
        or os.getenv("MODAL_IMAGE_ID")
        or os.getenv("MODAL_TASK_ID")
        or os.getenv("MODAL_ENVIRONMENT")
    ):
        return "modal"
    return "local"


def validate_stream_frame_bytes(raw_bytes: bytes) -> Image.Image:
    """Validate ephemeral stream frame bytes in memory (<=2MB, JPEG/PNG/WEBP, <=25MP)."""
    if not raw_bytes:
        raise ImageValidationError(400, "Stream frame payload is empty.")
    if len(raw_bytes) > MAX_STREAM_FRAME_BYTES:
        raise ImageValidationError(413, "Stream frame exceeds the 2 MB maximum size limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            fmt = (verify_img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    400,
                    "Unsupported stream frame format. Only JPEG, PNG, and WEBP are allowed.",
                )
            verify_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    400,
                    "Unsupported stream frame format. Only JPEG, PNG, and WEBP are allowed.",
                )
            if (img.width * img.height) > Image.MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    413,
                    "Stream frame exceeds the 25 megapixel safety limit.",
                )
            oriented = ImageOps.exif_transpose(img)
            return oriented.convert("RGB")
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            413,
            "Stream frame exceeds the 25 megapixel safety limit.",
        ) from exc
    except (UnidentifiedImageError, SyntaxError, OSError, ValueError) as exc:
        raise ImageValidationError(
            400,
            "Uploaded frame is not a valid JPEG, PNG, or WEBP image.",
        ) from exc


def validate_and_load_image_bytes(
    raw_bytes: bytes,
    filename: str,
) -> tuple[Image.Image, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Verify <=10MB size, JPEG/PNG/WEBP magic format, <=25MP pixels, and raw metadata."""
    if not raw_bytes:
        raise ImageValidationError(400, "Uploaded image is empty.")
    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise ImageValidationError(413, "Image exceeds the 10 MB maximum size limit.")

    provenance = inspect_raw_provenance(raw_bytes=raw_bytes, filename=filename)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            fmt = (verify_img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    400,
                    "Unsupported image format. Only JPEG, PNG, and WEBP images are allowed.",
                )
            verify_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    400,
                    "Unsupported image format. Only JPEG, PNG, and WEBP images are allowed.",
                )
            if (img.width * img.height) > Image.MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    413,
                    "Image resolution exceeds the 25 megapixel safety limit.",
                )
            file_details = extract_file_details(
                raw_bytes=raw_bytes,
                filename=filename,
                pil_image=img,
            )
            provenance = scan_pil_exif_for_ai(img, file_details["exif_info"], provenance)
            oriented = ImageOps.exif_transpose(img)
            rgb_pil = oriented.convert("RGB")
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            413,
            "Image resolution exceeds the 25 megapixel safety limit.",
        ) from exc
    except (UnidentifiedImageError, SyntaxError, OSError, ValueError) as exc:
        raise ImageValidationError(
            400,
            "Uploaded file is not a valid JPEG, PNG, or WEBP image.",
        ) from exc

    image_rgb = np.asarray(rgb_pil, dtype=np.uint8)
    return rgb_pil, image_rgb, file_details, provenance


def _ensure_rgb_pil(image: Image.Image) -> Image.Image:
    """Strictly orient and convert any PIL image to 3-channel RGB."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode != "RGB":
        return oriented.convert("RGB")
    return oriented


def _ensure_rgb_array(image_rgb: np.ndarray) -> np.ndarray:
    """Ensure contiguous uint8 3-channel RGB numpy array."""
    arr = np.asarray(image_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _downscale_for_analysis(
    rgb_pil: Image.Image,
    image_rgb: np.ndarray,
    max_side: int = MAX_ANALYSIS_LONG_SIDE,
) -> tuple[Image.Image, np.ndarray]:
    """Downscale oversized images once to max_side on longest axis."""
    h, w = image_rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return rgb_pil, image_rgb
    scale = max_side / float(long_side)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    resized_arr = np.ascontiguousarray(
        cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.uint8,
    )
    return Image.fromarray(resized_arr), resized_arr


def _build_aspect_preserving_views(rgb_pil: Image.Image, max_views: int = 3) -> list[Image.Image]:
    """Generate square aspect-preserving crops (max 448px) so tall/wide photos stay un-squashed."""
    rgb = _ensure_rgb_pil(rgb_pil)
    w, h = rgb.size
    short_side = min(w, h)
    long_side = max(w, h)
    if short_side < 16:
        return [rgb]

    if (long_side / max(1, short_side)) <= 1.22:
        target = min(short_side, 448)
        return [ImageOps.fit(rgb, (target, target), method=Image.Resampling.BICUBIC)]

    if h > w:
        positions = [0, h - short_side] if max_views <= 2 else [0, (h - short_side) // 2, h - short_side]
        crops = [rgb.crop((0, y, short_side, y + short_side)) for y in positions]
    else:
        positions = [0, w - short_side] if max_views <= 2 else [0, (w - short_side) // 2, w - short_side]
        crops = [rgb.crop((x, 0, x + short_side, short_side)) for x in positions]

    if short_side > 448:
        crops = [c.resize((448, 448), Image.Resampling.BICUBIC) for c in crops]
    return crops


def _resolve_two_class_indices(
    id2label: dict[Any, str],
    positive_tokens: tuple[str, ...],
    model_name: str,
) -> tuple[int, int]:
    """Resolve binary class indices dynamically from model.config.id2label."""
    pos_idx = real_idx = None
    for raw_idx, label in id2label.items():
        lowered = str(label).strip().lower()
        if any(tok == lowered or tok in lowered for tok in positive_tokens):
            pos_idx = int(raw_idx)
        elif "real" in lowered or "hum" in lowered:
            real_idx = int(raw_idx)
    if pos_idx is None or real_idx is None:
        raise RuntimeError(f"Unexpected id2label mapping for {model_name}: {id2label}")
    return pos_idx, real_idx


def _resolve_vit_indices(id2label: dict[Any, str]) -> tuple[int, int, int]:
    """Resolve 3-class indices dynamically from AI-vs-Deepfake-vs-Real id2label."""
    art_idx = df_idx = real_idx = None
    for raw_idx, label in id2label.items():
        lowered = str(label).strip().lower()
        if "artificial" in lowered:
            art_idx = int(raw_idx)
        elif "deepfake" in lowered:
            df_idx = int(raw_idx)
        elif "real" in lowered:
            real_idx = int(raw_idx)
    if art_idx is None or df_idx is None or real_idx is None:
        raise RuntimeError(f"Unexpected id2label mapping for {SECONDARY_MODEL_ID}: {id2label}")
    return art_idx, df_idx, real_idx


def _has_intact_oem_exif(provenance: dict[str, Any]) -> tuple[bool, str]:
    """Check whether intact Make + Model + (ExposureTime or FNumber) OEM camera EXIF is present."""
    oem = provenance.get("oem_camera_exif") or {}
    fields = set(oem.get("camera_fields_present") or [])
    has_oem = bool(
        ("Make" in fields)
        and ("Model" in fields)
        and (("ExposureTime" in fields) or ("FNumber" in fields))
    )
    make = (oem.get("make") or "").strip()
    model = (oem.get("model") or "").strip()
    if has_oem:
        label = model if (make and model and model.lower().startswith(make.lower())) else f"{make} {model}".strip()
        return True, f"Camera EXIF: {label}"
    return False, "No Camera Data (normal for web/social downloads)"


def _resolve_yunet_path() -> Path | None:
    """Locate preloaded YuNet ONNX file or download once when online."""
    candidates: list[Path] = []
    env_path = os.getenv("VERISCAN_YUNET_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / YUNET_FILENAME)
    backend_dir = Path(__file__).resolve().parents[1]
    candidates.append(backend_dir / "models" / YUNET_FILENAME)

    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 50_000:
            return cand

    if os.getenv("HF_HUB_OFFLINE", "").strip() == "1":
        return None

    target = candidates[-1]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, str(target))
        if target.is_file() and target.stat().st_size > 50_000:
            return target
    except Exception:
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
    return None


def compute_stage1_scores(
    *,
    p_primary: float,
    p_secondary: float,
    primary_is_smaug: bool,
    p_face_v2: float | None,
    p_face_v1: float | None,
    face_min_px: int,
    face_area_ratio: float,
    raiw_detected: bool,
    raiw_confidence: float,
    has_oem_exif: bool,
) -> dict[str, Any]:
    """Compute v3.3.0 Stage 1 whole_score, dual-face face_score, and stage1_score."""
    if primary_is_smaug:
        whole_score = 0.75 * p_primary + 0.25 * p_secondary
        if p_primary >= 0.68:
            whole_score = max(whole_score, p_primary)
    else:
        whole_score = 0.55 * p_primary + 0.45 * p_secondary
        if max(p_primary, p_secondary) >= 0.85:
            whole_score = max(
                whole_score,
                0.75 * max(p_primary, p_secondary) + 0.25 * min(p_primary, p_secondary),
            )

    face_score: float | None = None
    if p_face_v2 is not None and p_face_v1 is not None:
        face_score = 0.55 * p_face_v2 + 0.45 * p_face_v1

        # Clear Face-Swap Boost (movie/portrait face swaps with multi-model corroboration)
        hi_face = max(p_face_v1, p_face_v2)
        lo_face = min(p_face_v1, p_face_v2)
        if face_min_px >= 85 and hi_face >= 0.72 and lo_face >= 0.38:
            face_score = max(face_score, hi_face)

        # Distant Mirror-Selfie Guard
        if face_min_px < 95 and face_area_ratio < 0.03 and whole_score < 0.45:
            if not (p_face_v1 >= 0.85 and p_face_v2 >= 0.85):
                face_score = min(face_score, 0.48)

        face_score = round(min(1.0, max(0.0, face_score)), 4)

    stage1_score = max(whole_score, face_score) if face_score is not None else whole_score

    if raiw_detected and raiw_confidence >= 0.85:
        stage1_score = max(stage1_score, 0.90)

    if has_oem_exif and stage1_score < 0.78:
        stage1_score *= 0.80

    return {
        "whole_score": round(min(1.0, max(0.0, whole_score)), 4),
        "face_score": face_score,
        "stage1_score": round(min(1.0, max(0.0, stage1_score)), 4),
    }


def evaluate_stage2_decision(
    *,
    stage1_score: float,
    bg_ai_score: float | None,
) -> dict[str, Any]:
    """Run v3.3.0 Stage 2 promotion / true partial edit gate ONLY when stage1_score < 0.58."""
    # Critical Full-AI Promotion Rule (e.g., whole borderline + strong AI background -> Full AI)
    if bg_ai_score is not None and stage1_score >= 0.42 and bg_ai_score >= 0.70:
        return {
            "stage_exited": "stage2_ai_promoted",
            "verdict_tier": "ai",
            "verdict": "Likely AI-Generated",
            "final_score": round(min(1.0, max(bg_ai_score, 0.72)), 4),
            "manipulation_scope": "Full-Frame AI Generation",
        }

    # True Partial Edit ONLY when Stage 1 / subject is genuinely Authentic (< 0.42)
    if (
        bg_ai_score is not None
        and stage1_score < 0.42
        and bg_ai_score >= 0.76
        and (bg_ai_score - stage1_score) >= 0.34
    ):
        return {
            "stage_exited": "stage2_partial",
            "verdict_tier": "partial",
            "verdict": "Partially AI-Edited",
            "final_score": round(min(0.68, max(0.46, 0.38 + 0.34 * bg_ai_score)), 4),
            "manipulation_scope": "AI Background Replacement / Outpainting",
        }

    if stage1_score >= 0.42:
        return {
            "stage_exited": "stage2_authentic",
            "verdict_tier": "uncertain",
            "verdict": "Uncertain / Needs Review",
            "final_score": round(stage1_score, 4),
            "manipulation_scope": "None Confirmed",
        }

    return {
        "stage_exited": "stage2_authentic",
        "verdict_tier": "authentic",
        "verdict": "Likely Authentic",
        "final_score": round(stage1_score, 4),
        "manipulation_scope": "None Detected",
    }


def extract_textured_background_strips(
    rgb_pil: Image.Image,
    image_rgb: np.ndarray,
    face_box_px: list[int] | None,
) -> tuple[dict[str, Image.Image], list[str], dict[str, Any]]:
    """Extract 4 outer background strips (excluding subject/face) & filter low-texture zones."""
    rgb = _ensure_rgb_pil(rgb_pil)
    arr = _ensure_rgb_array(image_rgb)
    h, w = arr.shape[:2]

    bw = max(48, int(w * 0.24))
    bh = max(48, int(h * 0.24))
    if face_box_px:
        fx0, fy0, fx1, fy1 = face_box_px
        top_h = max(48, min(bh, fy0)) if fy0 >= 48 else bh
        bot_y0 = min(h - 48, max(h - bh, fy1)) if (h - fy1) >= 48 else (h - bh)
        left_w = max(48, min(bw, fx0)) if fx0 >= 48 else bw
        right_x0 = min(w - 48, max(w - bw, fx1)) if (w - fx1) >= 48 else (w - bw)
    else:
        top_h, bot_y0, left_w, right_x0 = bh, h - bh, bw, w - bw

    strip_coords = {
        "top": (0, 0, w, max(32, top_h)),
        "bottom": (0, max(0, min(h - 32, bot_y0)), w, h),
        "left": (0, 0, max(32, left_w), h),
        "right": (max(0, min(w - 32, right_x0)), 0, w, h),
    }

    textured_crops: dict[str, Image.Image] = {}
    ignored_strips: list[str] = []
    for name, (x0, y0, x1, y1) in strip_coords.items():
        if x1 - x0 < 24 or y1 - y0 < 24:
            ignored_strips.append(name)
            continue
        crop = rgb.crop((x0, y0, x1, y1))
        gray_u8 = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
        edges = cv2.Canny(gray_u8, 60, 150)
        edge_ratio = float(np.count_nonzero(edges)) / float(max(1, edges.size))
        if lap_var < 85.0 or edge_ratio < 0.035:
            ignored_strips.append(name)
        else:
            textured_crops[name] = crop

    perim_fx = compute_perimeter_forensics(arr)
    return textured_crops, ignored_strips, perim_fx


def build_simple_checks(
    *,
    verdict_tier: str,
    whole_score: float,
    face_score: float | None,
    has_oem_exif: bool,
    exif_status: str,
    provenance: dict[str, Any],
) -> list[dict[str, str]]:
    """Build 4 non-contradictory plain-English check items aligned to 0.42 / 0.58 thresholds."""
    if whole_score >= 0.58:
        whole_status = "AI Detected"
        whole_summary = f"Whole-image models flagged strong synthetic patterns ({whole_score * 100:.1f}%)."
    elif whole_score >= 0.42:
        whole_status = "Needs Review"
        whole_summary = f"Whole-image models showed moderate or mixed synthetic signals ({whole_score * 100:.1f}%)."
    else:
        whole_status = "Looks Real"
        whole_summary = f"Whole-image models align with natural photography ({whole_score * 100:.1f}%)."

    if face_score is not None:
        if face_score >= 0.58:
            face_status = "AI Detected"
            face_summary = f"Dual-model face check flagged synthetic or face-swap artifacts ({face_score * 100:.1f}%)."
        elif face_score >= 0.42:
            face_status = "Needs Review"
            face_summary = f"Face check showed borderline facial anomalies ({face_score * 100:.1f}%)."
        else:
            face_status = "Looks Real"
            face_summary = f"Dual-model face check found no facial swap anomalies ({face_score * 100:.1f}%)."
    else:
        if verdict_tier == "ai":
            face_status = "AI Detected"
            face_summary = "Matches Full-Frame AI generation patterns."
        else:
            face_status = "Looks Real"
            face_summary = "No eligible close-up face detected; subject matches natural capture."

    if verdict_tier == "ai":
        bg_status = "AI Detected"
        bg_summary = "Full-Frame AI Scene across both subject and surroundings."
    elif verdict_tier == "partial":
        bg_status = "AI Detected"
        bg_summary = "Authentic subject detected, but outer background shows AI replacement or outpainting."
    else:
        bg_status = "Looks Real"
        bg_summary = "Outer background aligns with an authentic photograph."

    if has_oem_exif:
        meta_status = "Verified"
        meta_summary = f"{exif_status} preserved."
    elif provenance.get("provenance_ai_detected"):
        tool = provenance.get("source_tool") or "Metadata tag"
        meta_status = "AI Tagged"
        meta_summary = f"Embedded metadata mentions {tool} (purely informational)."
    else:
        meta_status = "No Camera Data"
        meta_summary = "No Camera Data (normal for web/social downloads)."

    return [
        {"id": "whole_image", "label": "Whole-Image AI Check", "status": whole_status, "summary": whole_summary},
        {"id": "face", "label": "Face & Subject Check", "status": face_status, "summary": face_summary},
        {"id": "background", "label": "Background & Edges Check", "status": bg_status, "summary": bg_summary},
        {"id": "provenance", "label": "Camera Origin & Metadata", "status": meta_status, "summary": meta_summary},
    ]


def analyze_pil_image(
    pil_image: Image.Image,
    raw_bytes: bytes | None = None,
    filename: str = "image.jpg",
    include_visuals: bool = False,
    *,
    detector: Any,
    visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
    file_details: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reusable core pipeline ensuring 100% parity across Web, Extension, and live frames."""
    # Extract EXIF before ImageOps.exif_transpose() strips original EXIF tags.
    if provenance is None:
        raw_exif_probe: dict[str, Any] = {}
        try:
            exif_data = pil_image.getexif()
            if exif_data:
                from PIL import ExifTags

                for tag_id, val in exif_data.items():
                    raw_exif_probe[str(ExifTags.TAGS.get(tag_id, tag_id))] = val
        except Exception:
            pass
        provenance = scan_pil_exif_for_ai(
            pil_image,
            raw_exif_probe,
            {"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        )

    rgb_pil = _ensure_rgb_pil(pil_image)
    image_rgb = np.asarray(rgb_pil, dtype=np.uint8)
    backend_env = _resolve_backend_env()

    if raw_bytes is not None:
        sha256_hash = (
            file_details["sha256_hash"]
            if file_details and file_details.get("sha256_hash")
            else hashlib.sha256(raw_bytes).hexdigest()
        )
    else:
        sha256_hash = hashlib.sha256(rgb_pil.tobytes()).hexdigest()

    if file_details is None:
        w, h = rgb_pil.size
        file_details = {
            "filename": filename,
            "resolution": f"{w}x{h}",
            "width": w,
            "height": h,
            "format": "RGB",
            "file_size_bytes": len(raw_bytes) if raw_bytes is not None else len(image_rgb.tobytes()),
            "sha256_hash": sha256_hash,
            "exif_info": {},
        }

    using_hooks = hasattr(detector, "__dict__") and (
        ("_infer_stage1_models" in detector.__dict__)
        or ("_infer_stage2_bg" in detector.__dict__)
        or ("_infer_raiw" in detector.__dict__)
    )
    cache_obj = getattr(detector, "_bytes_cache", None)
    cache_lock = getattr(detector, "_cache_lock", None)
    cache_key = (DETECTOR_LOGIC_VERSION, sha256_hash, bool(include_visuals))

    if cache_obj is not None and cache_lock is not None and not using_hooks:
        with cache_lock:
            cached = cache_obj.get(cache_key)
            if cached is not None:
                cache_obj.move_to_end(cache_key)
                out = copy.deepcopy(cached)
                out["file_details"] = file_details
                out["provenance"] = provenance
                return out

    detection = detector.analyze_image_spatial(
        rgb_pil=rgb_pil,
        image_rgb=image_rgb,
        provenance=provenance,
        label=filename,
    )

    heatmap_image = None
    frequency_spectrum = None
    if include_visuals:
        if visual_fn is not None:
            heatmap_image, frequency_spectrum = visual_fn(image_rgb, sha256_hash)
        else:
            heatmap_image = generate_ela_heatmap_base64(image_rgb)
            frequency_spectrum = compute_frequency_spectrum(image_rgb)

    forensic_summary = detection.get("forensic_summary") or {}
    signal_breakdown = dict(detection.get("signal_breakdown") or {})
    technical_details = dict(detection.get("technical_details") or {})
    resolved_tier = detection.get("verdict_tier") or (
        "authentic"
        if str(detection.get("verdict", "")).lower() in ("authentic", "likely authentic")
        else "ai"
    )
    signal_breakdown["logic_version"] = DETECTOR_LOGIC_VERSION
    signal_breakdown["backend_env"] = backend_env
    signal_breakdown["verdict_tier"] = resolved_tier
    technical_details["logic_version"] = DETECTOR_LOGIC_VERSION
    technical_details["backend_env"] = backend_env

    payload = {
        "verdict": detection["verdict"],
        "verdict_tier": resolved_tier,
        "synthetic_probability": detection["synthetic_probability"],
        "manipulation_type": detection["manipulation_type"],
        "manipulation_scope": detection.get("manipulation_scope") or detection["manipulation_type"],
        "logic_version": DETECTOR_LOGIC_VERSION,
        "backend_env": backend_env,
        "technical_details": technical_details,
        "signal_breakdown": signal_breakdown,
        "forensic_summary": forensic_summary,
        "simple_checks": detection.get("simple_checks", []),
        "provenance": provenance,
        "file_details": file_details,
        "heatmap_image": heatmap_image,
        "frequency_spectrum": frequency_spectrum,
        "ela_heatmap": heatmap_image,
        "fft_plot": frequency_spectrum,
    }

    if cache_obj is not None and cache_lock is not None and not using_hooks:
        with cache_lock:
            cache_obj[cache_key] = copy.deepcopy(payload)
            cache_obj.move_to_end(cache_key)
            if len(cache_obj) > MAX_CACHE_ENTRIES:
                cache_obj.popitem(last=False)

    return payload


def analyze_image_bytes(
    raw_bytes: bytes,
    filename: str,
    include_visuals: bool = True,
    *,
    detector: Any,
    visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Validate uploaded bytes and delegate to unified analyze_pil_image pipeline."""
    rgb_pil, _image_rgb, file_details, provenance = validate_and_load_image_bytes(raw_bytes, filename)
    return analyze_pil_image(
        pil_image=rgb_pil,
        raw_bytes=raw_bytes,
        filename=filename,
        include_visuals=include_visuals,
        detector=detector,
        visual_fn=visual_fn,
        file_details=file_details,
        provenance=provenance,
    )


class DeepfakeDetector:
    """v3.3.0 Waterfall detector: Smaug (or Ateeqq fallback) + AI-vs-Deepfake-vs-Real + Dual Face (v2 + v1)."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_cuda_amp = self.device.type == "cuda"
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veriscan-fx")
        self._bytes_cache: OrderedDict[tuple[str, str, bool], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()
        offline_only = os.getenv("HF_HUB_OFFLINE", "").strip() == "1"

        # Face detectors: MTCNN (tuned [0.55, 0.65, 0.70]) -> OpenCV YuNet -> Multi-Cascade + Tilt Haar
        self.mtcnn = None
        try:
            from facenet_pytorch import MTCNN  # type: ignore

            self.mtcnn = MTCNN(
                keep_all=True,
                thresholds=[0.55, 0.65, 0.70],
                device=self.device,
            )
            logger.info("Loaded MTCNN face detector.")
        except Exception:
            self.mtcnn = None

        self.yunet = None
        yunet_path = _resolve_yunet_path()
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (320, 320), score_threshold=0.50, nms_threshold=0.3
                )
                logger.info("Loaded OpenCV YuNet face detector.")
            except Exception:
                self.yunet = None

        cascade_dir = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_default.xml")
        self.face_cascade_alt = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_alt2.xml")
        self.face_cascade_profile = cv2.CascadeClassifier(cascade_dir + "haarcascade_profileface.xml")

        # 1. Primary Whole-Image Detector: Smaug-AI-Image-Detector (with safe fallback to Ateeqq)
        self.smaug_detector = None
        self.ai_processor = None
        self.ai_model = None
        self.ai_id2label: dict[int, str] = {}
        self.ai_pos_idx = 0
        self.ai_hum_idx = 1
        self.primary_model_id = FALLBACK_MODEL_A_ID
        self.fallback_active = True

        try:
            smaug_dir = snapshot_download(PRIMARY_SMAUG_MODEL_ID, local_files_only=offline_only)
            if smaug_dir not in sys.path:
                sys.path.insert(0, smaug_dir)
            from smaug_image_detect import SmaugImageDetect  # type: ignore

            smaug = SmaugImageDetect.from_pretrained(PRIMARY_SMAUG_MODEL_ID)
            if hasattr(smaug, "to"):
                smaug = smaug.to(self.device)
            if hasattr(smaug, "eval"):
                smaug.eval()
            self.smaug_detector = smaug
            self.primary_model_id = PRIMARY_SMAUG_MODEL_ID
            self.fallback_active = False
            logger.info("Loaded Primary Whole-Image Detector: %s (fallback_active=False)", PRIMARY_SMAUG_MODEL_ID)
        except Exception as exc:
            self.fallback_active = True
            logger.error(
                "FALLBACK ACTIVE: Smaug-AI-Image-Detector unavailable (%s); using %s instead.",
                exc,
                FALLBACK_MODEL_A_ID,
            )
            self.ai_processor = AutoImageProcessor.from_pretrained(FALLBACK_MODEL_A_ID, local_files_only=offline_only)
            self.ai_model = AutoModelForImageClassification.from_pretrained(
                FALLBACK_MODEL_A_ID, local_files_only=offline_only
            ).to(self.device)
            self.ai_model.eval()
            self.ai_id2label = {int(k): str(v) for k, v in self.ai_model.config.id2label.items()}
            self.ai_pos_idx, self.ai_hum_idx = _resolve_two_class_indices(
                self.ai_id2label, ("ai", "artificial", "fake"), FALLBACK_MODEL_A_ID
            )
            logger.info("Loaded Fallback Primary (%s) id2label=%s", FALLBACK_MODEL_A_ID, self.ai_id2label)

        # 2. Secondary Whole-Image Detector: AI-vs-Deepfake-vs-Real
        self.vit_processor = AutoImageProcessor.from_pretrained(SECONDARY_MODEL_ID, local_files_only=offline_only)
        self.vit_model = AutoModelForImageClassification.from_pretrained(
            SECONDARY_MODEL_ID, local_files_only=offline_only
        ).to(self.device)
        self.vit_model.eval()
        self.vit_id2label = {int(k): str(v) for k, v in self.vit_model.config.id2label.items()}
        self.vit_art_idx, self.vit_df_idx, self.vit_real_idx = _resolve_vit_indices(self.vit_id2label)
        logger.info("Loaded Secondary (%s) id2label=%s", SECONDARY_MODEL_ID, self.vit_id2label)

        # 3a. Face-Swap Specialist v1: deepfake-detector-model-v1
        self.df_v1_processor = AutoImageProcessor.from_pretrained(FACE_V1_MODEL_ID, local_files_only=offline_only)
        self.df_v1_model = AutoModelForImageClassification.from_pretrained(
            FACE_V1_MODEL_ID, local_files_only=offline_only
        ).to(self.device)
        self.df_v1_model.eval()
        self.df_v1_id2label = {int(k): str(v) for k, v in self.df_v1_model.config.id2label.items()}
        self.df_v1_fake_idx, self.df_v1_real_idx = _resolve_two_class_indices(
            self.df_v1_id2label, ("fake", "deepfake"), FACE_V1_MODEL_ID
        )
        logger.info("Loaded Face v1 (%s) id2label=%s", FACE_V1_MODEL_ID, self.df_v1_id2label)

        # 3b. Face-Swap Specialist v2: Deep-Fake-Detector-v2-Model
        self.df_v2_processor = None
        self.df_v2_model = None
        self.df_v2_id2label: dict[int, str] = {}
        self.df_v2_fake_idx = 1
        self.df_v2_real_idx = 0
        try:
            self.df_v2_processor = AutoImageProcessor.from_pretrained(FACE_V2_MODEL_ID, local_files_only=offline_only)
            self.df_v2_model = AutoModelForImageClassification.from_pretrained(
                FACE_V2_MODEL_ID, local_files_only=offline_only
            ).to(self.device)
            self.df_v2_model.eval()
            self.df_v2_id2label = {int(k): str(v) for k, v in self.df_v2_model.config.id2label.items()}
            self.df_v2_fake_idx, self.df_v2_real_idx = _resolve_two_class_indices(
                self.df_v2_id2label, ("deepfake", "fake"), FACE_V2_MODEL_ID
            )
            logger.info("Loaded Face v2 (%s) id2label=%s", FACE_V2_MODEL_ID, self.df_v2_id2label)
        except Exception as exc:
            logger.warning("Face v2 model unavailable (%s); using Face v1 score.", exc)

        # 4. Optional RAIW Source Classifier
        self.raiw_classifier = SourceClassifier.from_pretrained(RAIW_MODEL_ID)
        logger.info("Loaded optional RAIW classifier (%s).", RAIW_MODEL_ID)

    def _autocast_ctx(self):
        if self.use_cuda_amp:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def get_face_detector_status(self) -> tuple[bool, str]:
        """Report whether a face detector backend is active and which tier is primary."""
        if getattr(self, "mtcnn", None) is not None:
            return True, "mtcnn"
        if getattr(self, "yunet", None) is not None:
            return True, "yunet"
        for name, attr in (
            ("haar_default", "face_cascade"),
            ("haar_alt2", "face_cascade_alt"),
            ("haar_profile", "face_cascade_profile"),
        ):
            clf = getattr(self, attr, None)
            if clf is not None and not clf.empty():
                return True, name
        return False, "none"

    def _detect_face_box(self, arr_rgb: np.ndarray) -> tuple[list[int] | None, str]:
        """Detect largest face box [x, y, w, h] via MTCNN / YuNet -> multi-cascade + tilt/CLAHE Haar."""
        h, w = arr_rgb.shape[:2]

        if getattr(self, "mtcnn", None) is not None:
            try:
                boxes, _ = self.mtcnn.detect(Image.fromarray(arr_rgb))
                if boxes is not None and len(boxes) > 0:
                    best = max(boxes, key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
                    bx0, by0, bx1, by1 = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    return [max(0, bx0), max(0, by0), max(1, bx1 - bx0), max(1, by1 - by0)], "mtcnn"
            except Exception:
                pass

        if getattr(self, "yunet", None) is not None:
            try:
                bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
                self.yunet.setInputSize((w, h))
                _, faces = self.yunet.detect(bgr)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda r: float(r[2]) * float(r[3]))
                    bx, by, bw, bh = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    if bw >= 24 and bh >= 24:
                        return [max(0, bx), max(0, by), min(w, bw), min(h, bh)], "yunet"
            except Exception:
                pass

        gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)
        for name, clf in (
            ("haar_default", getattr(self, "face_cascade", None)),
            ("haar_alt2", getattr(self, "face_cascade_alt", None)),
            ("haar_profile", getattr(self, "face_cascade_profile", None)),
        ):
            if clf is None or clf.empty():
                continue
            detected = clf.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
            if len(detected) > 0:
                fx, fy, fw, fh = max(detected, key=lambda b: int(b[2]) * int(b[3]))
                return [int(fx), int(fy), int(fw), int(fh)], name

        # CLAHE contrast boost + subtle tilt recovery for dark movie lighting & tilted portraits
        clahe_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        clf_alt = getattr(self, "face_cascade_alt", None) or getattr(self, "face_cascade", None)
        if clf_alt is not None and not clf_alt.empty():
            detected = clf_alt.detectMultiScale(clahe_gray, scaleFactor=1.08, minNeighbors=4, minSize=(36, 36))
            if len(detected) > 0:
                fx, fy, fw, fh = max(detected, key=lambda b: int(b[2]) * int(b[3]))
                return [int(fx), int(fy), int(fw), int(fh)], "haar_clahe"

            for angle in (-15.0, 15.0):
                mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
                rot = cv2.warpAffine(clahe_gray, mat, (w, h))
                detected = clf_alt.detectMultiScale(rot, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
                if len(detected) > 0:
                    fx, fy, fw, fh = max(detected, key=lambda b: int(b[2]) * int(b[3]))
                    return [int(fx), int(fy), int(fw), int(fh)], "haar_tilted"

        return None, "none"

    def _detect_closeup_face(self, rgb_pil: Image.Image, image_rgb: np.ndarray) -> dict[str, Any]:
        """Resolution-aware face gate: eligible if face_min_px >= 72 OR (face_min_px >= 52 and ratio >= 0.02)."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        h, w = arr.shape[:2]

        box_xywh, detector_used = self._detect_face_box(arr)
        if box_xywh is None:
            return {
                "face_detected": False,
                "closeup_qualified": False,
                "face_detector_used": detector_used,
                "face_box_px": None,
                "face_min_px": 0,
                "face_area_ratio": 0.0,
                "face_crop": None,
            }

        fx, fy, fw, fh = box_xywh
        face_min_px = int(min(fw, fh))
        face_area_ratio = round((fw * fh) / float(max(1, w * h)), 5)
        closeup_qualified = (face_min_px >= 72) or (face_min_px >= 52 and face_area_ratio >= 0.02)

        face_crop = None
        if closeup_qualified:
            pad_x = int(fw * 0.25)
            pad_y = int(fh * 0.25)
            rx0 = max(0, fx - pad_x)
            ry0 = max(0, fy - pad_y)
            rx1 = min(w, fx + fw + pad_x)
            ry1 = min(h, fy + fh + pad_y)
            face_crop = rgb.crop((rx0, ry0, max(rx0 + 48, rx1), max(ry0 + 48, ry1)))

        return {
            "face_detected": True,
            "closeup_qualified": closeup_qualified,
            "face_detector_used": detector_used,
            "face_box_px": [fx, fy, fx + fw, fy + fh],
            "face_min_px": face_min_px,
            "face_area_ratio": face_area_ratio,
            "face_crop": face_crop,
        }

    def _infer_raiw(self, rgb_pil: Image.Image) -> dict[str, Any]:
        """Run optional raiw-source-classify; ignore when unknown/low confidence."""
        rgb = _ensure_rgb_pil(rgb_pil)
        res = self.raiw_classifier.classify(rgb)
        return {
            "detected": bool(res.synthetic_detected),
            "confidence": float(res.confidence),
            "label": str(res.label),
            "prob": float(res.synthetic_probability),
        }

    def _extract_smaug_prob(self, pil_img: Image.Image) -> float:
        """Invoke SmaugImageDetect and normalize output cleanly into [0.0, 1.0]."""
        with torch.inference_mode(), self._autocast_ctx():
            raw = self.smaug_detector(pil_img)
        if isinstance(raw, dict):
            val = raw.get("ai_probability", raw.get("probability", raw.get("score", 0.0)))
        elif isinstance(raw, torch.Tensor):
            val = float(raw.detach().float().mean().item())
        elif isinstance(raw, (list, tuple)):
            val = float(raw[0])
        else:
            val = float(raw)
        return min(1.0, max(0.0, float(val)))

    def _infer_stage1_models(
        self,
        rgb_pil: Image.Image,
        full_views: list[Image.Image],
        face_crop: Image.Image | None,
    ) -> dict[str, Any]:
        """Stage 1 forward passes across Primary (Smaug or Ateeqq), Secondary, and Dual-Face."""
        if getattr(self, "smaug_detector", None) is not None:
            p_primary = self._extract_smaug_prob(rgb_pil)
            primary_is_smaug = True
        else:
            a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=full_views, return_tensors="pt").items()}
            with torch.inference_mode(), self._autocast_ctx():
                a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            p_primary = float(a_probs[:, self.ai_pos_idx].mean().item())
            primary_is_smaug = False

        b_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=full_views, return_tensors="pt").items()}
        with torch.inference_mode(), self._autocast_ctx():
            b_probs = torch.softmax(self.vit_model(**b_inputs).logits.float().cpu(), dim=-1)
        p_secondary = float((b_probs[:, self.vit_art_idx] + b_probs[:, self.vit_df_idx]).mean().item())

        p_face_v1 = None
        p_face_v2 = None
        if face_crop is not None:
            v1_inputs = {
                k: v.to(self.device) for k, v in self.df_v1_processor(images=[face_crop], return_tensors="pt").items()
            }
            with torch.inference_mode(), self._autocast_ctx():
                v1_probs = torch.softmax(self.df_v1_model(**v1_inputs).logits.float().cpu(), dim=-1)
            p_face_v1 = min(1.0, max(0.0, float(v1_probs[0, self.df_v1_fake_idx].item())))

            if getattr(self, "df_v2_model", None) is not None and self.df_v2_processor is not None:
                v2_inputs = {
                    k: v.to(self.device)
                    for k, v in self.df_v2_processor(images=[face_crop], return_tensors="pt").items()
                }
                with torch.inference_mode(), self._autocast_ctx():
                    v2_probs = torch.softmax(self.df_v2_model(**v2_inputs).logits.float().cpu(), dim=-1)
                p_face_v2 = min(1.0, max(0.0, float(v2_probs[0, self.df_v2_fake_idx].item())))
            else:
                p_face_v2 = p_face_v1

        return {
            "primary_is_smaug": primary_is_smaug,
            "p_primary": min(1.0, max(0.0, p_primary)),
            "p_secondary": min(1.0, max(0.0, p_secondary)),
            "p_face_v2": p_face_v2,
            "p_face_v1": p_face_v1,
        }

    def _infer_stage2_bg(self, bg_crops: list[Image.Image]) -> float | None:
        """Stage 2 scoring of textured outer background strips via active Primary + Secondary models."""
        if not bg_crops:
            return None

        fitted = [ImageOps.fit(crop, (384, 384), method=Image.Resampling.BICUBIC) for crop in bg_crops]

        if getattr(self, "smaug_detector", None) is not None:
            p_prim_list = [self._extract_smaug_prob(crop) for crop in bg_crops]
            w_p, w_s = 0.70, 0.30
        else:
            a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=fitted, return_tensors="pt").items()}
            with torch.inference_mode(), self._autocast_ctx():
                a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            p_prim_list = [float(a_probs[idx, self.ai_pos_idx].item()) for idx in range(len(fitted))]
            w_p, w_s = 0.55, 0.45

        b_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=fitted, return_tensors="pt").items()}
        with torch.inference_mode(), self._autocast_ctx():
            b_probs = torch.softmax(self.vit_model(**b_inputs).logits.float().cpu(), dim=-1)

        strip_scores: list[float] = []
        for idx, bg_p in enumerate(p_prim_list):
            bg_s = float((b_probs[idx, self.vit_art_idx] + b_probs[idx, self.vit_df_idx]).item())
            strip_scores.append(min(1.0, max(0.0, w_p * bg_p + w_s * bg_s)))

        top_two = sorted(strip_scores, reverse=True)[:2]
        return round(sum(top_two) / float(len(top_two)), 4)

    def analyze_image_spatial(
        self,
        rgb_pil: Image.Image,
        image_rgb: np.ndarray,
        provenance: dict[str, Any],
        label: str = "image",
        is_video: bool = False,
    ) -> dict[str, Any]:
        """Run strict v3.3.0 2-Stage Waterfall pipeline on an RGB image."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        rgb, arr = _downscale_for_analysis(rgb, arr, max_side=MAX_ANALYSIS_LONG_SIDE)

        # STAGE 1: Full AI & Dual-Face Gate
        face_info = self._detect_closeup_face(rgb, arr)
        full_views = _build_aspect_preserving_views(rgb, max_views=3)

        if "_infer_raiw" in self.__dict__:
            raiw_res = self._infer_raiw(rgb)
            raiw_future = None
        else:
            raiw_future = self._executor.submit(self._infer_raiw, rgb)
            raiw_res = None

        s1_models = self._infer_stage1_models(rgb, full_views, face_info["face_crop"])
        if raiw_res is None and raiw_future is not None:
            raiw_res = raiw_future.result()

        primary_is_smaug = bool(s1_models.get("primary_is_smaug"))
        primary_model_name = (
            getattr(self, "primary_model_id", None)
            or (PRIMARY_SMAUG_MODEL_ID if primary_is_smaug else FALLBACK_MODEL_A_ID)
        )
        p_primary = float(s1_models["p_primary"])
        p_secondary = float(s1_models["p_secondary"])
        p_face_v2 = float(s1_models["p_face_v2"]) if s1_models.get("p_face_v2") is not None else None
        p_face_v1 = float(s1_models["p_face_v1"]) if s1_models.get("p_face_v1") is not None else None

        raiw_detected = bool((raiw_res or {}).get("detected"))
        raiw_confidence = float((raiw_res or {}).get("confidence") or 0.0)
        raiw_label = str((raiw_res or {}).get("label") or "unknown")
        has_oem_exif, exif_status = _has_intact_oem_exif(provenance)

        s1 = compute_stage1_scores(
            p_primary=p_primary,
            p_secondary=p_secondary,
            primary_is_smaug=primary_is_smaug,
            p_face_v2=p_face_v2,
            p_face_v1=p_face_v1,
            face_min_px=face_info["face_min_px"],
            face_area_ratio=face_info["face_area_ratio"],
            raiw_detected=raiw_detected,
            raiw_confidence=raiw_confidence,
            has_oem_exif=has_oem_exif,
        )
        whole_score = s1["whole_score"]
        face_score = s1["face_score"]
        stage1_score = s1["stage1_score"]

        textured_bg_strips: list[str] = []
        bg_ai_score: float | None = None
        bg_ela_delta: float | None = None

        # HARD EXIT GATE — Full AI / Face-Swap (>= 0.58)
        if stage1_score >= 0.58:
            stage_exited = "stage1_ai"
            verdict_tier = "ai"
            verdict = "Likely AI-Generated"
            final_score = stage1_score
            manipulation_scope = (
                "Facial Deepfake / Face-Swap"
                if (face_score is not None and face_score >= 0.58 and whole_score < 0.45)
                else "Full-Frame AI Generation"
            )
        else:
            # STAGE 2: Background / Partial Edit Check (ONLY when stage1_score < 0.58)
            crops_map, _, perim_fx = extract_textured_background_strips(
                rgb, arr, face_info["face_box_px"]
            )
            textured_bg_strips = list(crops_map.keys())
            bg_ela_delta = round(float(perim_fx.get("max_ela_mean_diff") or 0.0), 3)

            if len(textured_bg_strips) >= 2:
                bg_ai_score = self._infer_stage2_bg(list(crops_map.values()))

            s2 = evaluate_stage2_decision(
                stage1_score=stage1_score,
                bg_ai_score=bg_ai_score,
            )
            stage_exited = s2["stage_exited"]
            verdict_tier = s2["verdict_tier"]
            verdict = s2["verdict"]
            final_score = s2["final_score"]
            manipulation_scope = s2["manipulation_scope"]

        synthetic_probability = round(final_score * 100.0, 2)

        if verdict_tier == "ai":
            if stage_exited == "stage2_ai_promoted":
                where_ai = "Elevated Stage 1 signal confirmed by high AI patterns across outer background regions."
                where_authentic = "No verified authentic camera regions detected."
            elif manipulation_scope == "Facial Deepfake / Face-Swap":
                where_ai = "Dual face-swap detectors flagged manipulation on the subject's face."
                where_authentic = "Outer frame regions showed lower whole-image synthetic signal."
            else:
                where_ai = "Whole-image neural detectors flagged full-frame AI generation."
                where_authentic = "No verified authentic camera regions detected."
        elif verdict_tier == "partial":
            where_ai = "Outer background strips show strong AI replacement or outpainting signals."
            where_authentic = "Central subject passed Stage 1 authenticity checks."
        elif verdict_tier == "uncertain":
            where_ai = "Borderline Stage 1 signal without clear background AI contrast."
            where_authentic = "Inconclusive; manual review recommended."
        else:
            where_ai = "None — neural classifiers indicate natural capture."
            where_authentic = "Subject and background align with authentic camera photography."

        simple_checks = build_simple_checks(
            verdict_tier=verdict_tier,
            whole_score=whole_score,
            face_score=face_score,
            has_oem_exif=has_oem_exif,
            exif_status=exif_status,
            provenance=provenance,
        )

        backend_env = _resolve_backend_env()
        technical_details = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "primary_model": primary_model_name,
            "fallback_active": not primary_is_smaug,
            "p_primary": round(p_primary, 4),
            "p_secondary": round(p_secondary, 4),
            "p_face_v2": round(p_face_v2, 4) if p_face_v2 is not None else "skipped",
            "p_face_v1": round(p_face_v1, 4) if p_face_v1 is not None else "skipped",
            "whole_score": whole_score,
            "face_score": face_score if face_score is not None else "skipped",
            "face_min_px": face_info["face_min_px"],
            "face_area_ratio": face_info["face_area_ratio"],
            "face_box_px": face_info["face_box_px"],
            "face_detector_used": face_info["face_detector_used"],
            "textured_bg_strips": textured_bg_strips,
            "bg_ai_score": bg_ai_score,
            "bg_ela_delta": bg_ela_delta,
            "stage_exited": stage_exited,
            "has_oem_exif": has_oem_exif,
            "final_score": final_score,
            # Drawer & PDF compatibility fields
            "p_a": round(p_primary, 4),
            "p_b": round(p_secondary, 4),
            "p_c_face": round(p_face_v1, 4) if p_face_v1 is not None else "skipped",
            "full_image_ai": round(p_primary * 100.0, 2),
            "deepfake_siglip": round((face_score if face_score is not None else p_primary) * 100.0, 2),
            "ai_vs_df_synthetic": round(p_secondary * 100.0, 2),
            "raiw_score": round(raiw_confidence * 100.0, 2) if (raiw_detected and raiw_confidence >= 0.85) else 0.0,
            "raiw_status": f"AI ({raiw_label})" if (raiw_detected and raiw_confidence >= 0.85) else "Ignored (Unknown / Low)",
            "face_ai": round((face_score if face_score is not None else whole_score) * 100.0, 2),
            "border_ai": round(bg_ai_score * 100.0, 2) if bg_ai_score is not None else 0.0,
            "exif_status": exif_status,
        }

        signal_breakdown = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "verdict_tier": verdict_tier,
            "manipulation_type": manipulation_scope,
            "ai_detector_score": round(p_primary * 100.0, 2),
            "vit_ai_score": round(p_secondary * 100.0, 2),
            "siglip_score": round((face_score if face_score is not None else whole_score) * 100.0, 2),
            "face_synthetic_score": round((face_score if face_score is not None else whole_score) * 100.0, 2),
            "background_synthetic_score": round(bg_ai_score * 100.0, 2) if bg_ai_score is not None else round(whole_score * 100.0, 2),
            "raiw_source_score": round(raiw_confidence * 100.0, 2) if (raiw_detected and raiw_confidence >= 0.85) else 0.0,
            "raiw_detected": bool(raiw_detected and raiw_confidence >= 0.85),
            "raiw_status": technical_details["raiw_status"],
            "exif_status": exif_status,
            "oem_camera_exif": provenance.get("oem_camera_exif") or {"intact": has_oem_exif},
            "provenance_ai_detected": bool(provenance.get("provenance_ai_detected")),
            "provenance_tool": provenance.get("source_tool"),
            "provenance_status": provenance.get("provenance_status") or "Informational Only",
            "raw_model_scores": {
                "full_image_ai": round(p_primary * 100.0, 2),
                "deepfake_siglip": round((p_face_v1 if p_face_v1 is not None else 0.0) * 100.0, 2),
                "ai_vs_df_vs_real": round(p_secondary * 100.0, 2),
            },
            "technical_details": technical_details,
        }

        forensic_summary = {
            "headline": f"{verdict} ({synthetic_probability:.1f}%)",
            "where_ai_included": where_ai,
            "where_authentic": where_authentic,
            "zone_breakdown": [
                {"zone": "Stage 1 Whole Image", "score": round(whole_score * 100.0, 2), "status": simple_checks[0]["status"]},
                {
                    "zone": "Stage 1 Dual-Face Crop",
                    "score": round(face_score * 100.0, 2) if face_score is not None else 0.0,
                    "status": simple_checks[1]["status"],
                },
                {
                    "zone": "Stage 2 Textured Background",
                    "score": round(bg_ai_score * 100.0, 2) if bg_ai_score is not None else 0.0,
                    "status": simple_checks[2]["status"],
                },
            ],
        }

        logger.info(
            "VERISCAN_METRICS %s",
            json.dumps(
                {
                    "label": label,
                    "v": DETECTOR_LOGIC_VERSION,
                    "primary": primary_model_name,
                    "stage": stage_exited,
                    "tier": verdict_tier,
                    "p_primary": round(p_primary, 4),
                    "p_secondary": round(p_secondary, 4),
                    "p_face_v2": p_face_v2,
                    "p_face_v1": p_face_v1,
                    "face": face_score,
                    "bg": bg_ai_score,
                    "final": final_score,
                }
            ),
        )

        return {
            "verdict": verdict,
            "verdict_tier": verdict_tier,
            "synthetic_probability": synthetic_probability,
            "manipulation_type": manipulation_scope,
            "manipulation_scope": manipulation_scope,
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "technical_details": technical_details,
            "signal_breakdown": signal_breakdown,
            "forensic_summary": forensic_summary,
            "simple_checks": simple_checks,
        }

    def analyze_pil_image(
        self,
        pil_image: Image.Image,
        raw_bytes: bytes | None = None,
        filename: str = "image.jpg",
        include_visuals: bool = False,
        visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Unified instance entrypoint usable for live frame checks as well as web/extension uploads."""
        return analyze_pil_image(
            pil_image=pil_image,
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=include_visuals,
            detector=self,
            visual_fn=visual_fn,
        )

    def score_frames_batched(self, frame_pils: list[Image.Image], label_prefix: str = "frame") -> list[dict[str, Any]]:
        """Score extracted video frames through v3.3.0 Stage 1 waterfall cleanly."""
        if not frame_pils:
            return []

        results: list[dict[str, Any]] = []
        for frame in frame_pils:
            rgb = _ensure_rgb_pil(frame)
            arr = _ensure_rgb_array(np.asarray(rgb, dtype=np.uint8))
            face_info = self._detect_closeup_face(rgb, arr)
            views = _build_aspect_preserving_views(rgb, max_views=1)
            ms = self._infer_stage1_models(rgb, views, face_info["face_crop"])
            raiw = self._infer_raiw(rgb)
            s1 = compute_stage1_scores(
                p_primary=float(ms["p_primary"]),
                p_secondary=float(ms["p_secondary"]),
                primary_is_smaug=bool(ms["primary_is_smaug"]),
                p_face_v2=float(ms["p_face_v2"]) if ms.get("p_face_v2") is not None else None,
                p_face_v1=float(ms["p_face_v1"]) if ms.get("p_face_v1") is not None else None,
                face_min_px=face_info["face_min_px"],
                face_area_ratio=face_info["face_area_ratio"],
                raiw_detected=bool(raiw["detected"]),
                raiw_confidence=float(raiw["confidence"]),
                has_oem_exif=False,
            )
            results.append(
                {
                    "score": round(s1["stage1_score"] * 100.0, 2),
                    "siglip_score": round(
                        (s1["face_score"] if s1["face_score"] is not None else ms["p_primary"]) * 100.0, 2
                    ),
                    "ai_detector_score": round(float(ms["p_primary"]) * 100.0, 2),
                    "vit_ai_score": round(float(ms["p_secondary"]) * 100.0, 2),
                    "raiw_source_score": round(float(raiw["confidence"]) * 100.0, 2)
                    if (raiw["detected"] and raiw["confidence"] >= 0.85)
                    else 0.0,
                }
            )
        return results

    def score_single_image(self, rgb_pil: Image.Image, tag: str = "frame") -> dict[str, Any]:
        """Score a single video frame via score_frames_batched."""
        return self.score_frames_batched([rgb_pil], label_prefix=tag)[0]

    def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        include_visuals: bool = True,
        visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Validate bytes and run unified analyze_pil_image pipeline."""
        return analyze_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=include_visuals,
            detector=self,
            visual_fn=visual_fn,
        )

    def analyze_video_frame(self, pil_image: Image.Image) -> dict[str, Any]:
        """Fast additive live video-frame scorer (no EXIF, no ELA, no FFT, no Stage 2, no DB writes)."""
        started = time.perf_counter()
        rgb = _ensure_rgb_pil(pil_image)
        arr = _ensure_rgb_array(np.asarray(rgb, dtype=np.uint8))
        rgb, arr = _downscale_for_analysis(rgb, arr, max_side=640)
        h, w = arr.shape[:2]

        # Run face detection with clear live-call threshold (min(w, h) >= 56) & 20% padding
        box_xywh, _ = self._detect_face_box(arr)
        face_crop = None
        face_box_px = None
        face_detected = False

        if box_xywh is not None:
            fx, fy, fw, fh = box_xywh
            if min(fw, fh) >= 56:
                face_detected = True
                face_box_px = [fx, fy, fx + fw, fy + fh]
                pad_x = int(fw * 0.20)
                pad_y = int(fh * 0.20)
                rx0 = max(0, fx - pad_x)
                ry0 = max(0, fy - pad_y)
                rx1 = min(w, fx + fw + pad_x)
                ry1 = min(h, fy + fh + pad_y)
                face_crop = rgb.crop((rx0, ry0, max(rx0 + 48, rx1), max(ry0 + 48, ry1)))

        # Primary whole-image score (reuses loaded global model without duplicating weights)
        primary_model_name = getattr(self, "primary_model_id", FALLBACK_MODEL_A_ID)
        if getattr(self, "smaug_detector", None) is not None:
            whole_score = self._extract_smaug_prob(rgb)
        else:
            views = _build_aspect_preserving_views(rgb, max_views=1)
            a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=views, return_tensors="pt").items()}
            with torch.inference_mode(), self._autocast_ctx():
                a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            whole_score = min(1.0, max(0.0, float(a_probs[:, self.ai_pos_idx].mean().item())))

        face_score: float | None = None
        if face_detected and face_crop is not None:
            v1_inputs = {
                k: v.to(self.device) for k, v in self.df_v1_processor(images=[face_crop], return_tensors="pt").items()
            }
            with torch.inference_mode(), self._autocast_ctx():
                v1_probs = torch.softmax(self.df_v1_model(**v1_inputs).logits.float().cpu(), dim=-1)
            p_face_v1 = min(1.0, max(0.0, float(v1_probs[0, self.df_v1_fake_idx].item())))

            if getattr(self, "df_v2_model", None) is not None and self.df_v2_processor is not None:
                v2_inputs = {
                    k: v.to(self.device)
                    for k, v in self.df_v2_processor(images=[face_crop], return_tensors="pt").items()
                }
                with torch.inference_mode(), self._autocast_ctx():
                    v2_probs = torch.softmax(self.df_v2_model(**v2_inputs).logits.float().cpu(), dim=-1)
                p_face_v2 = min(1.0, max(0.0, float(v2_probs[0, self.df_v2_fake_idx].item())))
            else:
                p_face_v2 = p_face_v1

            face_score = 0.55 * p_face_v2 + 0.45 * p_face_v1
            if max(p_face_v1, p_face_v2) >= 0.72 and min(p_face_v1, p_face_v2) >= 0.38:
                face_score = max(face_score, max(p_face_v1, p_face_v2))
            face_score = round(min(1.0, max(0.0, face_score)), 4)

        frame_score = max(whole_score, face_score) if face_score is not None else whole_score

        return {
            "frame_score": round(min(1.0, max(0.0, frame_score)), 4),
            "face_score": face_score,
            "whole_score": round(min(1.0, max(0.0, whole_score)), 4),
            "face_detected": face_detected,
            "face_box_px": face_box_px,
            "primary_model": primary_model_name,
            "fallback_active": bool(getattr(self, "fallback_active", getattr(self, "smaug_detector", None) is None)),
            "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
        }
