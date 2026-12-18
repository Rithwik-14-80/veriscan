"""Clean, deterministic 2-Stage Waterfall Deepfake & AI-Edit Detector (v3.2.0)."""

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
import threading
import urllib.request
from typing import Any, Callable

import cv2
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

DETECTOR_LOGIC_VERSION = "3.2.0"
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_ANALYSIS_LONG_SIDE = 1024
MAX_CACHE_ENTRIES = 64

MODEL_A_ID = "Ateeqq/ai-vs-human-image-detector"
MODEL_B_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"
MODEL_C_ID = "prithivMLmods/deepfake-detector-model-v1"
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
        raise RuntimeError(f"Unexpected id2label mapping for {MODEL_B_ID}: {id2label}")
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
    p_a: float,
    p_b: float,
    p_c_full: float,
    p_c_face: float | None,
    p_b_face: float | None,
    raiw_detected: bool,
    raiw_confidence: float,
    has_oem_exif: bool,
) -> dict[str, Any]:
    """Compute Stage 1 whole_score, face_score, and stage1_score strictly per v3.2.0 rules."""
    if abs(p_a - p_b) <= 0.35:
        whole_score = 0.50 * p_a + 0.50 * p_b
    elif p_c_full < 0.45 and not raiw_detected:
        whole_score = 0.70 * min(p_a, p_b) + 0.30 * max(p_a, p_b)
    else:
        whole_score = 0.50 * p_a + 0.50 * p_b

    face_score: float | None = None
    if p_c_face is not None and p_b_face is not None:
        face_score = 0.65 * p_c_face + 0.35 * p_b_face
        if p_c_face >= 0.80:
            face_score = max(face_score, p_c_face)
        face_score = round(min(1.0, max(0.0, face_score)), 4)

    stage1_score = max(whole_score, face_score) if face_score is not None else whole_score
    if raiw_detected and raiw_confidence >= 0.85:
        stage1_score = max(stage1_score, 0.88)
    if has_oem_exif and stage1_score < 0.80:
        stage1_score *= 0.78

    return {
        "whole_score": round(min(1.0, max(0.0, whole_score)), 4),
        "face_score": face_score,
        "stage1_score": round(min(1.0, max(0.0, stage1_score)), 4),
    }


def evaluate_stage2_decision(
    *,
    stage1_score: float,
    whole_score: float,
    face_score: float | None,
    bg_ai_score: float | None,
    bg_ela_delta: float | None,
    bg_seam_score: float | None,
) -> dict[str, Any]:
    """Run Stage 2 partial-edit gate cleanly ONLY when Stage 1 < 0.65."""
    subject_ref = face_score if face_score is not None else whole_score
    ela_confirmed = (
        (bg_seam_score is not None and bg_seam_score >= 25.0)
        or (bg_ela_delta is not None and bg_ela_delta >= 1.5)
    )
    partial_hit = bg_ai_score is not None and (
        (bg_ai_score >= 0.75 and (bg_ai_score - subject_ref) >= 0.25)
        or (bg_ai_score >= 0.84 and ela_confirmed)
    )

    if partial_hit and bg_ai_score is not None:
        return {
            "stage_exited": "stage2_partial",
            "verdict_tier": "partial",
            "verdict": "Partially AI-Edited",
            "final_score": round(min(0.68, max(0.46, 0.40 + 0.32 * bg_ai_score)), 4),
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
    """Extract 4 outer background strips (excluding subject center/face) & filter low-texture zones."""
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
    """Build 4 non-contradictory plain-English check items driven strictly by v3.2.0 values."""
    if whole_score >= 0.65:
        whole_status = "AI Detected"
        whole_summary = f"Whole-image models flagged strong synthetic patterns ({whole_score * 100:.1f}%)."
    elif whole_score >= 0.42:
        whole_status = "Needs Review"
        whole_summary = f"Whole-image models showed moderate or mixed synthetic signals ({whole_score * 100:.1f}%)."
    else:
        whole_status = "Looks Real"
        whole_summary = f"Whole-image models align with natural photography ({whole_score * 100:.1f}%)."

    if face_score is not None:
        if face_score >= 0.65:
            face_status = "AI Detected"
            face_summary = f"Close-up face inspection flagged synthetic facial features ({face_score * 100:.1f}%)."
        elif face_score >= 0.42:
            face_status = "Needs Review"
            face_summary = f"Close-up face inspection showed mixed facial signals ({face_score * 100:.1f}%)."
        else:
            face_status = "Looks Real"
            face_summary = f"Close-up face inspection found no swap artifacts ({face_score * 100:.1f}%)."
    else:
        if verdict_tier == "ai":
            face_status = "AI Detected"
            face_summary = "Matches Full-Frame AI generation patterns."
        else:
            face_status = "Looks Real"
            face_summary = "No close-up face swap anomalies detected (small or distant face skipped)."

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
    """Reusable core pipeline ensuring 100% parity across Web, Extension, and live video frames."""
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

    if provenance is None:
        provenance = {"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}}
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
    signal_breakdown["logic_version"] = DETECTOR_LOGIC_VERSION
    signal_breakdown["backend_env"] = backend_env
    resolved_tier = detection.get("verdict_tier") or (
        "authentic"
        if str(detection.get("verdict", "")).lower() in ("authentic", "likely authentic")
        else "ai"
    )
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
    """2-Stage Waterfall detector using YuNet/MTCNN/Haar face gating + 3 HF transformers + optional RAIW."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_cuda_amp = self.device.type == "cuda"
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veriscan-fx")
        self._bytes_cache: OrderedDict[tuple[str, str, bool], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

        # Primary Face Detector: OpenCV YuNet ONNX (fast, accurate on tilted & small faces)
        self.yunet = None
        yunet_path = _resolve_yunet_path()
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (320, 320), score_threshold=0.55, nms_threshold=0.3
                )
                logger.info("Loaded OpenCV YuNet face detector.")
            except Exception:
                self.yunet = None

        # Secondary Face Detector: MTCNN if facenet-pytorch is present in environment
        self.mtcnn = None
        if self.yunet is None:
            try:
                from facenet_pytorch import MTCNN  # type: ignore

                self.mtcnn = MTCNN(keep_all=True, device=self.device)
                logger.info("Loaded MTCNN face detector.")
            except Exception:
                self.mtcnn = None

        # Fallback Face Detectors: Haar Frontal Default + Alt2 + Profile
        cascade_dir = cv2.data.haarcascades
        self.face_cascade = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_default.xml")
        self.face_cascade_alt = cv2.CascadeClassifier(cascade_dir + "haarcascade_frontalface_alt2.xml")
        self.face_cascade_profile = cv2.CascadeClassifier(cascade_dir + "haarcascade_profileface.xml")

        # Model A: Modern AI vs Human (Primary Whole-Image)
        self.ai_processor = AutoImageProcessor.from_pretrained(MODEL_A_ID)
        self.ai_model = AutoModelForImageClassification.from_pretrained(MODEL_A_ID).to(self.device)
        self.ai_model.eval()
        self.ai_id2label = {int(k): str(v) for k, v in self.ai_model.config.id2label.items()}
        self.ai_pos_idx, self.ai_hum_idx = _resolve_two_class_indices(
            self.ai_id2label, ("ai", "artificial", "fake"), MODEL_A_ID
        )
        logger.info("Loaded Model A (%s) id2label=%s", MODEL_A_ID, self.ai_id2label)

        # Model B: AI vs Deepfake vs Real (Secondary Whole-Image + Close-Up Face)
        self.vit_processor = AutoImageProcessor.from_pretrained(MODEL_B_ID)
        self.vit_model = AutoModelForImageClassification.from_pretrained(MODEL_B_ID).to(self.device)
        self.vit_model.eval()
        self.vit_id2label = {int(k): str(v) for k, v in self.vit_model.config.id2label.items()}
        self.vit_art_idx, self.vit_df_idx, self.vit_real_idx = _resolve_vit_indices(self.vit_id2label)
        logger.info("Loaded Model B (%s) id2label=%s", MODEL_B_ID, self.vit_id2label)

        # Model C: Face Deepfake Specialist
        self.df_processor = AutoImageProcessor.from_pretrained(MODEL_C_ID)
        self.df_model = AutoModelForImageClassification.from_pretrained(MODEL_C_ID).to(self.device)
        self.df_model.eval()
        self.df_id2label = {int(k): str(v) for k, v in self.df_model.config.id2label.items()}
        self.df_fake_idx, self.df_real_idx = _resolve_two_class_indices(
            self.df_id2label, ("fake", "deepfake"), MODEL_C_ID
        )
        logger.info("Loaded Model C (%s) id2label=%s", MODEL_C_ID, self.df_id2label)

        # Optional RAIW Classifier
        self.raiw_classifier = SourceClassifier.from_pretrained(RAIW_MODEL_ID)
        logger.info("Loaded optional RAIW classifier (%s).", RAIW_MODEL_ID)

    def _autocast_ctx(self):
        if self.use_cuda_amp:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _detect_face_box(self, arr_rgb: np.ndarray) -> tuple[list[int] | None, str]:
        """Detect largest face box [x, y, w, h] using YuNet / MTCNN -> Haar multi-cascade + tilt fallback."""
        h, w = arr_rgb.shape[:2]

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

        if getattr(self, "mtcnn", None) is not None:
            try:
                boxes, _ = self.mtcnn.detect(Image.fromarray(arr_rgb))
                if boxes is not None and len(boxes) > 0:
                    best = max(boxes, key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
                    bx0, by0, bx1, by1 = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    return [max(0, bx0), max(0, by0), max(1, bx1 - bx0), max(1, by1 - by0)], "mtcnn"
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

        # Subtle tilt recovery (-15 / +15 deg) for tilted faces or headphone angles when straight Haar misses
        for angle in (-15.0, 15.0):
            clf = getattr(self, "face_cascade_alt", None) or getattr(self, "face_cascade", None)
            if clf is None or clf.empty():
                break
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            rot = cv2.warpAffine(gray, mat, (w, h))
            detected = clf.detectMultiScale(rot, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(detected) > 0:
                fx, fy, fw, fh = max(detected, key=lambda b: int(b[2]) * int(b[3]))
                return [int(fx), int(fy), int(fw), int(fh)], "haar_tilted"

        return None, "none"

    def _detect_closeup_face(self, rgb_pil: Image.Image, image_rgb: np.ndarray) -> dict[str, Any]:
        """Detect face; eligible ONLY when face_area_ratio >= 0.05 and face_min_px >= 64 (+25% padding)."""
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
        closeup_qualified = (face_area_ratio >= 0.05) and (face_min_px >= 64)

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

    def _infer_stage1_models(
        self,
        full_views: list[Image.Image],
        face_crop: Image.Image | None,
    ) -> dict[str, float | None]:
        """Stage 1 forward passes: Model A on full image, Model B & C batched across full + face crop."""
        a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=full_views, return_tensors="pt").items()}
        bc_images = list(full_views) + ([face_crop] if face_crop is not None else [])
        b_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=bc_images, return_tensors="pt").items()}
        c_inputs = {k: v.to(self.device) for k, v in self.df_processor(images=bc_images, return_tensors="pt").items()}

        with torch.inference_mode(), self._autocast_ctx():
            a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            b_probs = torch.softmax(self.vit_model(**b_inputs).logits.float().cpu(), dim=-1)
            c_probs = torch.softmax(self.df_model(**c_inputs).logits.float().cpu(), dim=-1)

        n_full = len(full_views)
        p_a = float(a_probs[:, self.ai_pos_idx].mean().item())
        p_b = float((b_probs[:n_full, self.vit_art_idx] + b_probs[:n_full, self.vit_df_idx]).mean().item())
        p_c_full = float(c_probs[:n_full, self.df_fake_idx].mean().item())

        p_c_face = float(c_probs[n_full, self.df_fake_idx].item()) if face_crop is not None else None
        p_b_face = (
            float((b_probs[n_full, self.vit_art_idx] + b_probs[n_full, self.vit_df_idx]).item())
            if face_crop is not None
            else None
        )

        return {
            "p_a": min(1.0, max(0.0, p_a)),
            "p_b": min(1.0, max(0.0, p_b)),
            "p_c_full": min(1.0, max(0.0, p_c_full)),
            "p_c_face": min(1.0, max(0.0, p_c_face)) if p_c_face is not None else None,
            "p_b_face": min(1.0, max(0.0, p_b_face)) if p_b_face is not None else None,
        }

    def _infer_stage2_bg(self, bg_crops: list[Image.Image]) -> float | None:
        """Stage 2 single batched pass of Model A & Model B over textured outer background strips."""
        if not bg_crops:
            return None

        fitted = [ImageOps.fit(crop, (384, 384), method=Image.Resampling.BICUBIC) for crop in bg_crops]
        a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=fitted, return_tensors="pt").items()}
        b_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=fitted, return_tensors="pt").items()}

        with torch.inference_mode(), self._autocast_ctx():
            a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            b_probs = torch.softmax(self.vit_model(**b_inputs).logits.float().cpu(), dim=-1)

        strip_scores: list[float] = []
        for idx in range(len(fitted)):
            bg_p_a = float(a_probs[idx, self.ai_pos_idx].item())
            bg_p_b = float((b_probs[idx, self.vit_art_idx] + b_probs[idx, self.vit_df_idx]).item())
            strip_scores.append(min(1.0, max(0.0, 0.55 * bg_p_a + 0.45 * bg_p_b)))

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
        """Run strict 2-Stage Waterfall pipeline on a single RGB image."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        rgb, arr = _downscale_for_analysis(rgb, arr, max_side=MAX_ANALYSIS_LONG_SIDE)

        # STAGE 1: Full AI / Deepfake Gate
        face_info = self._detect_closeup_face(rgb, arr)
        full_views = _build_aspect_preserving_views(rgb, max_views=3)

        if "_infer_raiw" in self.__dict__:
            raiw_res = self._infer_raiw(rgb)
            raiw_future = None
        else:
            raiw_future = self._executor.submit(self._infer_raiw, rgb)
            raiw_res = None

        s1_models = self._infer_stage1_models(full_views, face_info["face_crop"])
        if raiw_res is None and raiw_future is not None:
            raiw_res = raiw_future.result()

        p_a = float(s1_models["p_a"])
        p_b = float(s1_models["p_b"])
        p_c_full = float(s1_models["p_c_full"])
        p_c_face = float(s1_models["p_c_face"]) if s1_models["p_c_face"] is not None else None
        p_b_face = float(s1_models["p_b_face"]) if s1_models["p_b_face"] is not None else None

        raiw_detected = bool((raiw_res or {}).get("detected"))
        raiw_confidence = float((raiw_res or {}).get("confidence") or 0.0)
        raiw_label = str((raiw_res or {}).get("label") or "unknown")
        has_oem_exif, exif_status = _has_intact_oem_exif(provenance)

        s1 = compute_stage1_scores(
            p_a=p_a,
            p_b=p_b,
            p_c_full=p_c_full,
            p_c_face=p_c_face,
            p_b_face=p_b_face,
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

        # HARD EXIT GATE — Full AI / Deepfake (DO NOT RUN STAGE 2)
        if stage1_score >= 0.65:
            stage_exited = "stage1_ai"
            verdict_tier = "ai"
            verdict = "Likely AI-Generated"
            final_score = stage1_score
            manipulation_scope = (
                "Facial Deepfake / Face-Swap"
                if (face_score is not None and face_score >= 0.65 and whole_score < 0.50)
                else "Full-Frame AI Generation"
            )
        else:
            # STAGE 2: Background / Partial Edit Check (ONLY when Stage 1 < 0.65)
            crops_map, _, perim_fx = extract_textured_background_strips(
                rgb, arr, face_info["face_box_px"]
            )
            textured_bg_strips = list(crops_map.keys())
            bg_ela_delta = round(float(perim_fx.get("max_ela_mean_diff") or 0.0), 3)
            bg_seam_score = round(float(perim_fx.get("outpaint_seam_score") or 0.0), 2)

            if len(textured_bg_strips) >= 2:
                bg_ai_score = self._infer_stage2_bg(list(crops_map.values()))

            s2 = evaluate_stage2_decision(
                stage1_score=stage1_score,
                whole_score=whole_score,
                face_score=face_score,
                bg_ai_score=bg_ai_score,
                bg_ela_delta=bg_ela_delta,
                bg_seam_score=bg_seam_score,
            )
            stage_exited = s2["stage_exited"]
            verdict_tier = s2["verdict_tier"]
            verdict = s2["verdict"]
            final_score = s2["final_score"]
            manipulation_scope = s2["manipulation_scope"]

        synthetic_probability = round(final_score * 100.0, 2)

        if verdict_tier == "ai":
            where_ai = (
                "Close-up facial deepfake patterns detected on the subject face."
                if manipulation_scope == "Facial Deepfake / Face-Swap"
                else "Full-frame AI synthesis detected across both subject and background."
            )
            where_authentic = (
                "Outer surroundings appear secondary to facial deepfake artifacts."
                if manipulation_scope == "Facial Deepfake / Face-Swap"
                else "No verified authentic camera regions detected."
            )
        elif verdict_tier == "partial":
            where_ai = "Outer background strips show strong AI replacement or outpainting signals."
            where_authentic = "Central subject aligned with natural photography before Stage 2 background scan."
        elif verdict_tier == "uncertain":
            where_ai = "Borderline whole-image synthetic score detected without strong background contrast."
            where_authentic = "Inconclusive; manual inspection recommended."
        else:
            where_ai = "None — neural classifiers indicate natural capture."
            where_authentic = "Both subject and background align with authentic camera photography."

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
            "stage_exited": stage_exited,
            "p_a": round(p_a, 4),
            "p_b": round(p_b, 4),
            "p_c_full": round(p_c_full, 4),
            "p_c_face": round(p_c_face, 4) if p_c_face is not None else "skipped",
            "p_b_face": round(p_b_face, 4) if p_b_face is not None else "skipped",
            "whole_score": whole_score,
            "face_score": face_score if face_score is not None else "skipped",
            "face_box_px": face_info["face_box_px"],
            "face_min_px": face_info["face_min_px"],
            "face_area_ratio": face_info["face_area_ratio"],
            "face_detector_used": face_info["face_detector_used"],
            "textured_bg_strips": textured_bg_strips,
            "bg_ai_score": bg_ai_score,
            "bg_ela_delta": bg_ela_delta,
            "has_oem_exif": has_oem_exif,
            "final_score": final_score,
            # Drawer compatibility fields
            "full_image_ai": round(p_a * 100.0, 2),
            "deepfake_siglip": round((p_c_face if p_c_face is not None else p_c_full) * 100.0, 2),
            "ai_vs_df_synthetic": round(p_b * 100.0, 2),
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
            "ai_detector_score": round(p_a * 100.0, 2),
            "vit_ai_score": round(p_b * 100.0, 2),
            "siglip_score": round((p_c_face if p_c_face is not None else p_c_full) * 100.0, 2),
            "face_synthetic_score": round((face_score if face_score is not None else p_c_full) * 100.0, 2),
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
                "full_image_ai": round(p_a * 100.0, 2),
                "deepfake_siglip": round(p_c_full * 100.0, 2),
                "ai_vs_df_vs_real": round(p_b * 100.0, 2),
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
                    "zone": "Stage 1 Face Crop",
                    "score": round(face_score * 100.0, 2) if face_score is not None else round(p_c_full * 100.0, 2),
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
                    "stage": stage_exited,
                    "tier": verdict_tier,
                    "p_a": round(p_a, 4),
                    "p_b": round(p_b, 4),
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
        """Score extracted video frames through Stage 1 waterfall core cleanly."""
        if not frame_pils:
            return []

        results: list[dict[str, Any]] = []
        for frame in frame_pils:
            rgb = _ensure_rgb_pil(frame)
            arr = _ensure_rgb_array(np.asarray(rgb, dtype=np.uint8))
            face_info = self._detect_closeup_face(rgb, arr)
            views = _build_aspect_preserving_views(rgb, max_views=1)
            ms = self._infer_stage1_models(views, face_info["face_crop"])
            raiw = self._infer_raiw(rgb)
            s1 = compute_stage1_scores(
                p_a=float(ms["p_a"]),
                p_b=float(ms["p_b"]),
                p_c_full=float(ms["p_c_full"]),
                p_c_face=float(ms["p_c_face"]) if ms["p_c_face"] is not None else None,
                p_b_face=float(ms["p_b_face"]) if ms["p_b_face"] is not None else None,
                raiw_detected=bool(raiw["detected"]),
                raiw_confidence=float(raiw["confidence"]),
                has_oem_exif=False,
            )
            results.append(
                {
                    "score": round(s1["stage1_score"] * 100.0, 2),
                    "siglip_score": round(float(ms["p_c_full"]) * 100.0, 2),
                    "ai_detector_score": round(float(ms["p_a"]) * 100.0, 2),
                    "vit_ai_score": round(float(ms["p_b"]) * 100.0, 2),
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
