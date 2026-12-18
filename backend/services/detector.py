"""Spatial face-vs-background and perimeter outpainting detector with plain-English localization summaries."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import io
import json
import logging
import os
import threading
import time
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

DETECTOR_LOGIC_VERSION = "2.4.0"
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

AI_DETECTOR_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
DEEPFAKE_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
VIT_MODEL_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"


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
    """Verify <=10MB size, magic bytes, JPEG/PNG/WEBP format, <=25MP pixels, and raw provenance."""
    if not raw_bytes:
        raise ImageValidationError(400, "Uploaded image is empty.")
    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise ImageValidationError(413, "Image exceeds the 10 MB maximum size limit.")

    # Inspect raw bytes for C2PA/XMP BEFORE Pillow opens or decodes the image.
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


def analyze_image_bytes(
    raw_bytes: bytes,
    filename: str,
    include_visuals: bool = True,
    *,
    detector: Any,
    visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Single deterministic image analysis pipeline shared by Web (/api/v1/analyze) and Extension."""
    rgb_pil, image_rgb, file_details, provenance = validate_and_load_image_bytes(raw_bytes, filename)
    sha256_hash = file_details["sha256_hash"]
    backend_env = _resolve_backend_env()

    using_hooks = hasattr(detector, "__dict__") and (
        ("_infer_region" in detector.__dict__) or ("_infer_raiw" in detector.__dict__)
    )
    cache_obj = getattr(detector, "_bytes_cache", None)
    cache_lock = getattr(detector, "_cache_lock", None)
    cache_key = (DETECTOR_LOGIC_VERSION, sha256_hash, bool(include_visuals))

    if cache_obj is not None and cache_lock is not None and not using_hooks:
        with cache_lock:
            cached = cache_obj.get(cache_key)
            if cached is not None:
                cache_obj.move_to_end(cache_key)
                logger.info("BYTES_CACHE_HIT version=%s visuals=%s", DETECTOR_LOGIC_VERSION, include_visuals)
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
    if not technical_details:
        technical_details = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "full_image_ai": signal_breakdown.get("ai_detector_score", 0.0),
            "deepfake_siglip": signal_breakdown.get("siglip_score", 0.0),
            "ai_vs_df_synthetic": signal_breakdown.get("vit_ai_score", 0.0),
            "raiw_score": signal_breakdown.get("raiw_source_score", 0.0),
            "raiw_status": signal_breakdown.get("raiw_status", "Inconclusive / Unknown"),
            "face_ai": signal_breakdown.get("face_synthetic_score", 0.0),
            "border_ai": signal_breakdown.get("background_synthetic_score", 0.0),
            "exif_status": signal_breakdown.get("exif_status", "Missing / Stripped"),
        }
    signal_breakdown.setdefault("logic_version", DETECTOR_LOGIC_VERSION)
    signal_breakdown.setdefault("backend_env", backend_env)
    technical_details["logic_version"] = DETECTOR_LOGIC_VERSION
    technical_details["backend_env"] = backend_env

    payload = {
        "verdict": detection["verdict"],
        "synthetic_probability": detection["synthetic_probability"],
        "manipulation_type": detection["manipulation_type"],
        "manipulation_scope": detection["manipulation_type"],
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
    }

    if cache_obj is not None and cache_lock is not None and not using_hooks:
        with cache_lock:
            cache_obj[cache_key] = copy.deepcopy(payload)
            cache_obj.move_to_end(cache_key)
            if len(cache_obj) > MAX_CACHE_ENTRIES:
                cache_obj.popitem(last=False)

    return payload

# Temperature scaling factors soften overconfident single-model logit spikes
# observed on smoothed/bokeh/JPEG-compressed smartphone photos.
TEMP_AI_DETECTOR = 2.2
TEMP_AI_PERIMETER = 1.65
TEMP_DEEPFAKE_V1 = 1.6
TEMP_VIT_MULTI = 1.6

# ViT AI-vs-Deepfake-vs-Real exhibits a ~42% baseline offset on natural portraits;
# re-centering prevents baseline offset from inflating authentic scores.
VIT_BASELINE_OFFSET = 42.0


def _ensure_rgb_pil(image: Image.Image) -> Image.Image:
    """Strictly orient and convert any PIL image to 3-channel RGB (never BGR or RGBA)."""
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


# Max dimension used for OpenCV / crop extraction after metadata & SHA-256 are read.
MAX_ANALYSIS_LONG_SIDE = 1024
MAX_CACHE_ENTRIES = 64


def _downscale_for_analysis(
    rgb_pil: Image.Image,
    image_rgb: np.ndarray,
    max_side: int = MAX_ANALYSIS_LONG_SIDE,
) -> tuple[Image.Image, np.ndarray]:
    """Downscale oversized photos once to max_side on longest axis for fast OpenCV/crop analysis."""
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
    resized_pil = Image.fromarray(resized_arr)
    return resized_pil, resized_arr


def _build_aspect_preserving_views(rgb_pil: Image.Image, max_views: int = 3) -> list[Image.Image]:
    """Generate square aspect-preserving multi-crops (max 448px) so tall/wide photos stay fast and un-squashed."""
    rgb = _ensure_rgb_pil(rgb_pil)
    w, h = rgb.size
    short_side = min(w, h)
    long_side = max(w, h)
    if short_side < 16:
        return [rgb]

    aspect = long_side / max(1, short_side)
    if aspect <= 1.22:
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
    """Audit id2label case-insensitively and return (positive_idx, real_idx)."""
    pos_idx = None
    real_idx = None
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
    """Audit AI-vs-Deepfake-vs-Real id2label case-insensitively."""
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
        raise RuntimeError(f"Unexpected ViT id2label mapping: {id2label}")
    return art_idx, df_idx, real_idx


def _probs_to_label_dict(id2label: dict[int, str], probs: torch.Tensor) -> dict[str, float]:
    """Build exact {label_name: probability_pct} dictionary from model config id2label."""
    return {
        id2label[idx]: round(float(probs[idx].item()) * 100.0, 2)
        for idx in sorted(id2label.keys())
    }


def _recenter_score(raw_pct: float, baseline: float = VIT_BASELINE_OFFSET, base_floor: float = 18.0) -> float:
    """Remove natural-portrait baseline bias from multi-class ViT probabilities."""
    if raw_pct <= baseline:
        return round(max(0.0, (raw_pct / max(1.0, baseline)) * base_floor), 2)
    adjusted = base_floor + ((raw_pct - baseline) / max(1.0, 100.0 - baseline)) * (100.0 - base_floor)
    return round(min(100.0, max(0.0, adjusted)), 2)


def _recenter_vit_score(c_vit_raw: float) -> float:
    """Remove natural-portrait baseline bias from ViT combined score."""
    return _recenter_score(c_vit_raw, baseline=VIT_BASELINE_OFFSET, base_floor=18.0)


def _calibrated_ensemble_score(
    c_ai: float,
    c_df: float,
    c_vit_raw: float,
) -> dict[str, Any]:
    """Calibrated weighted ensemble requiring multi-model agreement above 85%."""
    c_vit = _recenter_vit_score(c_vit_raw)
    weighted = 0.45 * c_ai + 0.30 * c_df + 0.25 * c_vit

    scores = [c_ai, c_df, c_vit]
    sorted_scores = sorted(scores)
    top2_mean = (sorted_scores[1] + sorted_scores[2]) * 0.5
    other_two_mean = (sorted_scores[0] + sorted_scores[1]) * 0.5

    agree_50 = sum(1 for s in scores if s >= 50.0)
    agree_60 = sum(1 for s in scores if s >= 60.0)

    if agree_60 >= 2:
        score = min(98.5, max(weighted, 0.55 * top2_mean + 0.45 * weighted))
        agreement = "strong_consensus"
    elif agree_50 >= 2:
        score = min(84.0, 0.5 * weighted + 0.5 * top2_mean)
        agreement = "moderate_consensus"
    else:
        if other_two_mean < 22.0:
            score = min(weighted, 34.0)
        elif sorted_scores[2] >= 80.0 and other_two_mean >= 22.0:
            score = min(weighted + 10.0, 68.0)
        else:
            score = min(weighted, 52.0)
        agreement = "single_model_capped"

    return {
        "score": round(score, 2),
        "weighted": round(weighted, 2),
        "vit_recentered": c_vit,
        "agree_count": agree_50,
        "strong_agree_count": agree_60,
        "agreement_status": agreement,
    }


def _laplacian_std(rgb_pil: Image.Image) -> float:
    """Measure local edge/texture richness to guard against blank-wall false positives."""
    gray = cv2.cvtColor(np.asarray(_ensure_rgb_pil(rgb_pil), dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).std())


def _compute_fft_high_freq_ratio(image_rgb: np.ndarray) -> float:
    """Compute lightweight 2D FFT high-frequency energy ratio for spectral diagnostics."""
    gray = cv2.cvtColor(_ensure_rgb_array(image_rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    if min(h, w) < 32:
        return 0.0
    resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    fshift = np.fft.fftshift(np.fft.fft2(resized))
    mag = np.log1p(np.abs(fshift))
    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    low = float(np.mean(mag[(dist > 2) & (dist <= 32)]))
    high = float(np.mean(mag[(dist > 72) & (dist <= 125)]))
    return round(high / max(low, 1e-4), 3)


def _compute_fft_anomaly_score(fft_high_low: float) -> float:
    """Map high-to-low 2D FFT spectral ratio into a 0-100 frequency anomaly indicator."""
    return round(
        min(100.0, max(0.0, abs(fft_high_low - 0.65) * 120.0 + (15.0 if fft_high_low < 0.45 else 0.0))),
        2,
    )


def _compute_boundary_ela_ratio(
    image_rgb: np.ndarray,
    face_box: tuple[int, int, int, int],
    quality: int = 90,
) -> dict[str, float]:
    """Compute ELA intensity along head/shoulder contour plus texture-normalized fg/bg contrast."""
    rgb = _ensure_rgb_array(image_rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return {
            "boundary_ela_ratio": 0.0,
            "contour_ela": 0.0,
            "interior_ela": 0.0,
            "fg_bg_ela_diff": 0.0,
            "fg_bg_ela_norm_diff": 0.0,
        }

    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if recompressed is None:
        return {
            "boundary_ela_ratio": 0.0,
            "contour_ela": 0.0,
            "interior_ela": 0.0,
            "fg_bg_ela_diff": 0.0,
            "fg_bg_ela_norm_diff": 0.0,
        }

    ela = np.max(cv2.absdiff(bgr, recompressed), axis=2).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    h, w = ela.shape
    x0, y0, x1, y1 = face_box
    fw = max(24, x1 - x0)

    sy1 = min(h, y1 + int(fw * 0.45))
    sx0 = max(0, x0 - int(fw * 0.15))
    sx1 = min(w, x1 + int(fw * 0.15))

    subject_mask = np.zeros((h, w), dtype=np.uint8)
    subject_mask[y0:sy1, sx0:sx1] = 255

    k_outer = max(15, fw // 6)
    k_inner = max(11, fw // 8)
    dilated = cv2.dilate(subject_mask, np.ones((k_outer, k_outer), np.uint8))
    eroded = cv2.erode(subject_mask, np.ones((k_inner, k_inner), np.uint8))

    ring_mask = (dilated > 0) & (eroded == 0)
    interior_mask = eroded > 0
    bg_mask = dilated == 0

    contour_ela = float(np.mean(ela[ring_mask])) if np.any(ring_mask) else 0.0
    interior_ela = float(np.mean(ela[interior_mask])) if np.any(interior_mask) else 0.0
    bg_ela = float(np.mean(ela[bg_mask])) if np.any(bg_mask) else 0.0

    interior_grad = max(4.0, float(np.mean(grad_mag[interior_mask]))) if np.any(interior_mask) else 4.0
    bg_grad = max(4.0, float(np.mean(grad_mag[bg_mask]))) if np.any(bg_mask) else 4.0

    ratio = contour_ela / max(interior_ela, 1e-4) if interior_ela > 0.0 else 0.0
    fg_bg_diff = abs(interior_ela - bg_ela)
    fg_bg_norm_diff = abs((interior_ela / interior_grad) - (bg_ela / bg_grad))

    return {
        "boundary_ela_ratio": round(ratio, 3),
        "contour_ela": round(contour_ela, 3),
        "interior_ela": round(interior_ela, 3),
        "fg_bg_ela_diff": round(fg_bg_diff, 3),
        "fg_bg_ela_norm_diff": round(fg_bg_norm_diff, 4),
    }


def _zone_status_from_score(score: float, ai_threshold: float = 60.0, mild_threshold: float = 40.0) -> str:
    if score >= ai_threshold:
        return "AI Detected"
    if score >= mild_threshold:
        return "Mild Re-encoding / Noise"
    return "Authentic"


def build_forensic_summary(
    *,
    verdict: str,
    manipulation_type: str,
    synthetic_probability: float,
    face_score: float,
    background_score: float,
    center_subject_score: float,
    perimeter_zones: dict[str, float],
    perimeter_forensics: dict[str, Any],
    ela_metrics: dict[str, float],
    fft_high_low: float,
    provenance: dict[str, Any],
    is_video: bool = False,
) -> dict[str, Any]:
    """Generate a plain-English localization report naming where AI is detected vs. preserved."""
    outpaint_seam = float(perimeter_forensics.get("outpaint_seam_score", 0.0))
    border_stats = perimeter_forensics.get("borders", {})
    border_meta = [
        ("left_border", "Left Border"),
        ("right_border", "Right Border"),
        ("top_border", "Top Border"),
        ("bottom_border", "Bottom Border"),
    ]

    is_face_swap = manipulation_type.startswith("Face-Swap Deepfake")
    is_full_frame_ai = manipulation_type == "Full-Frame AI Generation" or (
        verdict == "Manipulated / Fully AI-Generated" and not provenance.get("provenance_ai_detected")
    )

    if verdict == "Authentic":
        subject_effective = round(min(face_score, 39.0), 2)
    else:
        subject_effective = round(face_score, 2)

    subject_status = _zone_status_from_score(subject_effective, ai_threshold=62.0, mild_threshold=38.0)
    if is_face_swap:
        subject_status = "AI Detected"
        subject_reason = (
            f"Deepfake face-manipulation models flagged anomalies across the tight face crop "
            f"and jawline/hairline boundary ({subject_effective:.1f}% confidence)."
        )
    elif is_full_frame_ai:
        subject_status = "AI Detected" if subject_effective >= 40.0 else "Mild Re-encoding / Noise"
        subject_reason = (
            "Subject evaluated inside a full-frame AI scene where whole-image detectors agree on synthetic origin."
        )
    elif subject_status == "AI Detected":
        subject_reason = "Face and central subject detectors flagged strong synthetic generation signatures."
    elif subject_status == "Mild Re-encoding / Noise":
        subject_reason = "Central subject shows low deepfake signal with mild re-encoding or compression variance."
    else:
        subject_reason = "No facial deepfake or blending anomalies detected by the face-manipulation models."

    zone_breakdown: list[dict[str, Any]] = [
        {
            "zone": "Face / Center Subject",
            "ai_score": subject_effective,
            "status": subject_status,
            "reason": subject_reason,
        }
    ]

    ai_flagged_descriptions: list[str] = []
    mild_descriptions: list[str] = []
    authentic_zone_names: list[str] = []

    if subject_status == "AI Detected":
        ai_flagged_descriptions.append(f"Center / Face ({subject_effective:.1f}% AI)")
    elif subject_status == "Mild Re-encoding / Noise":
        mild_descriptions.append(f"Center subject ({subject_effective:.1f}%, mild re-encoding trace only)")
    else:
        authentic_zone_names.append(f"Center / Face ({subject_effective:.1f}%)")

    for key, label in border_meta:
        b_ai = float(perimeter_zones.get(key, 0.0))
        b_stat = border_stats.get(key, {})
        seam_val = float(b_stat.get("zone_seam_score", 0.0))
        ela_diff = float(b_stat.get("ela_mean_diff", 0.0))
        noise_ratio = float(b_stat.get("noise_var_ratio", 1.0))

        # Suppress isolated border alerts on authentic scenes OR targeted face-swap deepfakes where background is real.
        if (verdict == "Authentic" or is_face_swap) and (b_ai >= 60.0 or seam_val < 28.0):
            status = "Authentic" if b_ai < 40.0 else "Mild Re-encoding / Noise"
            reason = (
                f"Background margin matches original camera/bokeh profile ({noise_ratio:.1f}x noise ratio, "
                f"{ela_diff:.2f} ELA diff)."
            )
        elif is_full_frame_ai and b_ai < 40.0:
            status = "Mild Re-encoding / Noise"
            reason = "Smooth or low-detail outer region within an overall full-frame AI-generated scene."
        else:
            status = _zone_status_from_score(b_ai, ai_threshold=60.0, mild_threshold=40.0)
            if status == "AI Detected":
                if seam_val >= 25.0 or ela_diff >= 0.25:
                    reason = f"Synthetic texture ({b_ai:.0f}% AI) with noise/ELA discontinuity vs. center ({ela_diff:.2f} ELA diff)."
                else:
                    reason = f"Generative fill / diffusion patterns detected along this outer margin ({b_ai:.0f}% AI)."
            elif status == "Mild Re-encoding / Noise":
                reason = f"Moderate compression variance ({ela_diff:.2f} ELA diff); inconclusive standalone synthetic trace."
            else:
                reason = f"Outer edge grain and compression match the center camera profile ({noise_ratio:.1f}x noise ratio)."

        zone_breakdown.append(
            {
                "zone": label,
                "ai_score": round(b_ai, 2),
                "status": status,
                "reason": reason,
            }
        )
        if status == "AI Detected":
            ai_flagged_descriptions.append(f"{label} ({b_ai:.0f}% AI)")
        elif status == "Authentic":
            authentic_zone_names.append(f"{label} ({b_ai:.0f}%)")
        else:
            mild_descriptions.append(f"{label} ({b_ai:.0f}%)")

    # ELA Seam Analysis zone entry
    all_borders_under_15 = all(
        float(perimeter_zones.get(k, 0.0)) < 15.0
        for k in ("left_border", "right_border", "top_border", "bottom_border")
    )
    boundary_ratio = float(ela_metrics.get("boundary_ela_ratio", 0.0))
    no_elevated_contour_seam = boundary_ratio <= 1.18
    norm_ela_diff = float(ela_metrics.get("fg_bg_ela_norm_diff", 0.0))

    ela_seam_norm = round(min(100.0, max(outpaint_seam, norm_ela_diff * 240.0)), 2)
    ela_seam_triggered = (
        outpaint_seam >= 32.0
        or norm_ela_diff >= 0.14
        or boundary_ratio >= 1.25
    )
    if all_borders_under_15 and no_elevated_contour_seam and outpaint_seam < 28.0:
        # Plain painted walls vs. bright patterned clothing naturally show raw ELA amplitude shifts;
        # when all neural borders are < 15% Authentic and no elevated contour seam exists, suppress false alarm.
        ela_status = "Mild Re-encoding / Noise" if outpaint_seam >= 20.0 else "Authentic"
        ela_reason = (
            f"No elevated contour ELA seam (ratio {boundary_ratio:.2f}) and all outer borders "
            f"tested Authentic (< 15%); texture-normalized variance stays within camera range."
        )
    elif ela_seam_triggered:
        ela_status = "AI Detected" if verdict != "Authentic" else "Mild Re-encoding / Noise"
        ela_reason = (
            f"Detectable foreground-to-border compression seam (outpaint seam {outpaint_seam:.1f}, "
            f"norm ELA diff {norm_ela_diff:.2f}, ratio {boundary_ratio:.2f})."
        )
    elif outpaint_seam >= 16.0:
        ela_status = "Mild Re-encoding / Noise"
        ela_reason = f"Minor compression variance across regions (seam index {outpaint_seam:.1f}), typical of social re-saving."
    else:
        ela_status = "Authentic"
        ela_reason = f"Uniform JPEG error levels between subject and edges (seam index {outpaint_seam:.1f})."

    zone_breakdown.append(
        {
            "zone": "ELA Seam Analysis",
            "ai_score": ela_seam_norm,
            "status": ela_status,
            "reason": ela_reason,
        }
    )

    # 2D FFT Frequency zone entry (visualized as 0-100 spectral anomaly indicator)
    fft_dev = _compute_fft_anomaly_score(fft_high_low)
    if fft_high_low < 0.42 or fft_high_low > 0.92:
        fft_status = "AI Detected" if verdict != "Authentic" else "Mild Re-encoding / Noise"
        fft_reason = f"High-to-low frequency roll-off ({fft_high_low:.3f}) deviates from typical optical sensor decay."
    elif fft_high_low < 0.55:
        fft_status = "Mild Re-encoding / Noise"
        fft_reason = f"Slight high-frequency attenuation ({fft_high_low:.3f}) from compression or portrait smoothing."
    else:
        fft_status = "Authentic"
        fft_reason = f"Balanced radial spatial frequency energy ({fft_high_low:.3f}) consistent with natural lenses."

    zone_breakdown.append(
        {
            "zone": "2D FFT Frequency",
            "ai_score": fft_dev,
            "status": fft_status,
            "reason": fft_reason,
        }
    )

    if is_face_swap:
        headline = (
            f"Face-Swap Deepfake detected ({synthetic_probability:.1f}% risk): facial manipulation localized to the face region."
            if not is_video
            else f"Face-Swap Deepfake video detected ({synthetic_probability:.1f}% peak risk across sampled frames)."
        )
        where_ai_included = (
            f"Facial manipulation / face-swap blending artifacts were detected across the Face Region "
            f"({subject_effective:.1f}% confidence across the tight face crop, jawline, and hairline boundary)."
        )
        where_authentic = (
            "The surrounding body and outer background scene appear consistent with an original camera recording "
            "(matching a targeted face-swap deepfake rather than a full-frame AI-generated scene)."
        )
    elif verdict in ("Manipulated / Fully AI-Generated", "Manipulated / Deepfake Detected"):
        headline = (
            f"Full-frame AI generation detected ({synthetic_probability:.1f}% risk) across both subject and background."
            if not is_video
            else f"Manipulated or synthetic video detected ({synthetic_probability:.1f}% peak risk across sampled frames)."
        )
        if provenance.get("provenance_ai_detected"):
            where_ai_included = (
                f"Embedded AI Content Credentials ({provenance.get('status_label')}) and full-frame generation patterns "
                "were detected across the entire image."
            )
        else:
            where_ai_included = "AI generation patterns were detected across the entire image (both subject and background)."
        where_authentic = "No verified authentic camera regions detected."
    elif verdict == "Partially Manipulated / AI-Edited":
        headline = f"Partial AI manipulation detected ({synthetic_probability:.1f}% risk): {manipulation_type}."
        if background_score >= 60.0 and "Background" not in " ".join(ai_flagged_descriptions):
            ai_flagged_descriptions.append(f"Outer background ({background_score:.0f}% AI)")
        if ai_flagged_descriptions:
            where_ai_included = (
                f"{', '.join(ai_flagged_descriptions)} — consistent with {manipulation_type} "
                f"and center-vs-border noise/ELA differential."
            )
        else:
            where_ai_included = f"Outer background and frame margins ({background_score:.1f}% AI) indicate {manipulation_type}."

        if subject_status == "Mild Re-encoding / Noise":
            where_authentic = (
                f"Center subject / face ({subject_effective:.1f}%) showed low deepfake signal "
                f"(mild re-encoding variance from composite export)."
            )
        elif authentic_zone_names:
            where_authentic = f"Preserved authentic regions: {', '.join(authentic_zone_names)}."
        else:
            where_authentic = "Face-manipulation models showed low synthetic probability on the central subject despite outer frame edits."
    elif verdict == "Suspicious / Needs Review":
        headline = (
            f"Borderline multi-signal anomalies detected ({synthetic_probability:.1f}% risk): manual review recommended."
        )
        where_ai_included = (
            "Multiple independent detectors showed moderate synthetic anomalies without reaching high-confidence full-AI consensus."
        )
        where_authentic = (
            "Signals remain below high-confidence AI thresholds; secondary regions show mixed or inconclusive evidence."
        )
    else:
        headline = (
            f"Authentic media ({synthetic_probability:.1f}% synthetic probability): no synthetic manipulations confirmed."
        )
        where_ai_included = (
            "No localized AI generation or outpainting detected across the subject, outer borders, or background."
        )
        if mild_descriptions:
            where_authentic = (
                f"Full frame shows consistent camera sensor noise and ELA profile; minor variance in "
                f"{', '.join(mild_descriptions)} reflects normal JPEG compression or low-light bokeh."
            )
        else:
            where_authentic = "Full frame (center subject, outer borders, and compression noise) appears consistent with real camera capture."

    return {
        "headline": headline,
        "where_ai_included": where_ai_included,
        "where_authentic": where_authentic,
        "zone_breakdown": zone_breakdown,
    }


def build_simple_checks(
    *,
    verdict: str,
    manipulation_type: str,
    global_ai: float,
    face_score: float,
    background_score: float,
    perimeter_score: float,
    provenance: dict[str, Any],
    face_deepfake_score: float = 0.0,
    face_min_px: int = 0,
    textured_bg_anomaly: bool = False,
) -> list[dict[str, str]]:
    """Build 4 strictly honest per-signal check rows without false alarms on tiny faces or flat walls."""
    verdict_lower = (verdict or "").lower()
    is_partial = "partially" in verdict_lower
    is_suspicious = "suspicious" in verdict_lower
    is_face_swap = manipulation_type.startswith("Face-Swap Deepfake") or "Facial Manipulation" in manipulation_type
    is_full_ai = (not is_partial) and (not is_suspicious) and (not is_face_swap) and (
        "manipulated" in verdict_lower or "ai-generated" in verdict_lower or "deepfake" in verdict_lower
    )
    oem_exif = provenance.get("oem_camera_exif") or {}
    oem_exif_intact = bool(oem_exif.get("intact"))

    if is_full_ai:
        whole_status = "AI Detected"
        whole_summary = "Multiple independent AI detectors found strong signs that this image was generated or heavily altered by AI."
    elif is_partial or is_face_swap or is_suspicious:
        whole_status = "Suspicious"
        whole_summary = (
            "Parts of this image show signs of manipulation while other regions look closer to a real photo."
            if (is_partial or is_face_swap)
            else "Multiple independent signals showed moderate synthetic suspicion; manual review is recommended."
        )
    else:
        whole_status = "Authentic"
        whole_summary = (
            "Whole-image checks look consistent with a natural photograph (mild single-model variance did not trigger consensus)."
            if global_ai >= 40.0
            else "Multi-detector whole-image checks look consistent with a natural photograph."
        )

    # Strictly per-signal Face check: never turn red on tiny/low-res faces (< 120px) unless localized swap confirmed.
    effective_face_metric = max(face_score, face_deepfake_score) if face_min_px >= 120 else face_score
    if is_face_swap or (face_min_px >= 140 and face_score >= 72.0):
        face_status = "AI Detected"
        face_summary = "Strong signs of facial manipulation, synthesis, or deepfake blending were found around the face."
    elif face_min_px >= 120 and effective_face_metric >= 48.0:
        face_status = "Suspicious"
        face_summary = "Moderate facial texture anomalies were detected and may indicate retouching or synthesis."
    else:
        face_status = "Authentic"
        face_summary = (
            "Small/distant face region showed no corroborated manipulation signals."
            if (0 < face_min_px < 120)
            else "Facial deepfake and subject-region checks look consistent with a real face."
        )

    # Strictly per-signal Background check: only flag red when textured strips + forensic seam discontinuity confirmed.
    bg_peak = max(background_score, perimeter_score)
    if textured_bg_anomaly or (is_full_ai and bg_peak >= 80.0):
        bg_status = "AI Detected"
        bg_summary = "Textured outer background regions and ELA seam checks show synthetic generation patterns."
    elif is_partial and "Background" in manipulation_type:
        bg_status = "Suspicious"
        bg_summary = "Outer background regions show synthetic or re-encoding differences relative to the central subject."
    else:
        bg_status = "Authentic"
        bg_summary = "Background walls, borders, and compression patterns look natural with no confirmed AI fill."

    c2pa_info = provenance.get("c2pa") or {}
    if provenance.get("provenance_ai_detected"):
        prov_status = "AI Tagged"
        tool = provenance.get("source_tool") or "Generative AI"
        prov_summary = f"Embedded file credentials explicitly identify AI creation or editing ({tool})."
    elif oem_exif.get("intact"):
        prov_status = "Verified"
        make = (oem_exif.get("make") or "").strip()
        model = (oem_exif.get("model") or "").strip()
        if make and model and model.lower().startswith(make.lower()):
            camera_label = model
        else:
            camera_label = f"{make} {model}".strip() or "Original Camera"
        prov_summary = f"Original camera details preserved ({camera_label})."
    elif c2pa_info.get("has_manifest") and not c2pa_info.get("validation_errors"):
        prov_status = "Verified"
        org = c2pa_info.get("signer_organization") or "Camera Credentials"
        prov_summary = f"Verified cryptographic Content Credentials found ({org})."
    else:
        prov_status = "Unavailable"
        prov_summary = "No camera metadata found — common in AI images and social media downloads."

    return [
        {
            "id": "whole_image",
            "label": "Whole-Image AI Check",
            "status": whole_status,
            "summary": whole_summary,
        },
        {
            "id": "face",
            "label": "Face & Subject Check",
            "status": face_status,
            "summary": face_summary,
        },
        {
            "id": "background",
            "label": "Background & Edges Check",
            "status": bg_status,
            "summary": bg_summary,
        },
        {
            "id": "provenance",
            "label": "Camera Origin & Metadata",
            "status": prov_status,
            "summary": prov_summary,
        },
    ]


def _compute_opencv_diagnostics(
    arr: np.ndarray,
    face_box: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Compute ELA boundary ratio, 2D FFT high-freq ratio, and perimeter noise/ELA stats together."""
    ela_metrics = _compute_boundary_ela_ratio(arr, face_box)
    fft_high_low = _compute_fft_high_freq_ratio(arr)
    fft_dev = _compute_fft_anomaly_score(fft_high_low)
    perimeter_forensics = compute_perimeter_forensics(arr)
    return {
        "ela_metrics": ela_metrics,
        "fft_high_low": fft_high_low,
        "fft_dev": fft_dev,
        "perimeter_forensics": perimeter_forensics,
    }


class DeepfakeDetector:
    """Loads SigLIP2 AI-vs-Human, SigLIP Deepfake-v1, and ViT AI-vs-Deepfake-vs-Real."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_cuda_amp = self.device.type == "cuda"
        if self.device.type == "cpu":
            cpu_threads = min(4, os.cpu_count() or 4)
            torch.set_num_threads(cpu_threads)
            logger.info("Configured PyTorch CPU intra-op threads=%d", cpu_threads)
        else:
            logger.info("Using CUDA GPU acceleration with float16 autocast.")

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veriscan-fx")
        self._result_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._bytes_cache: OrderedDict[tuple[str, str, bool], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            logger.warning("Failed to load Haar cascade from %s; will use portrait fallback ROI.", cascade_path)

        # Model 1: Modern photorealistic AI detector (Ateeqq/ai-vs-human-image-detector)
        self.ai_processor = AutoImageProcessor.from_pretrained(AI_DETECTOR_MODEL_ID)
        self.ai_model = AutoModelForImageClassification.from_pretrained(AI_DETECTOR_MODEL_ID).to(self.device)
        self.ai_model.eval()
        self.ai_id2label = {int(k): str(v) for k, v in self.ai_model.config.id2label.items()}
        self.ai_pos_idx, self.ai_hum_idx = _resolve_two_class_indices(
            self.ai_id2label, ("ai", "artificial", "fake"), AI_DETECTOR_MODEL_ID
        )
        logger.info(
            "Audited %s id2label=%s (ai_idx=%d, hum_idx=%d)",
            AI_DETECTOR_MODEL_ID,
            self.ai_id2label,
            self.ai_pos_idx,
            self.ai_hum_idx,
        )

        # Model 2: Deepfake detector (prithivMLmods/deepfake-detector-model-v1)
        self.df_processor = AutoImageProcessor.from_pretrained(DEEPFAKE_MODEL_ID)
        self.df_model = AutoModelForImageClassification.from_pretrained(DEEPFAKE_MODEL_ID).to(self.device)
        self.df_model.eval()
        self.df_id2label = {int(k): str(v) for k, v in self.df_model.config.id2label.items()}
        self.df_fake_idx, self.df_real_idx = _resolve_two_class_indices(
            self.df_id2label, ("fake", "deepfake"), DEEPFAKE_MODEL_ID
        )
        logger.info(
            "Audited %s id2label=%s (fake_idx=%d, real_idx=%d)",
            DEEPFAKE_MODEL_ID,
            self.df_id2label,
            self.df_fake_idx,
            self.df_real_idx,
        )

        # Model 3: Multi-class AI/Deepfake/Real ViT auxiliary model
        self.vit_processor = AutoImageProcessor.from_pretrained(VIT_MODEL_ID)
        self.vit_model = AutoModelForImageClassification.from_pretrained(VIT_MODEL_ID).to(self.device)
        self.vit_model.eval()
        self.vit_id2label = {int(k): str(v) for k, v in self.vit_model.config.id2label.items()}
        self.vit_art_idx, self.vit_df_idx, self.vit_real_idx = _resolve_vit_indices(self.vit_id2label)
        logger.info(
            "Audited %s id2label=%s (art=%d, df=%d, real=%d)",
            VIT_MODEL_ID,
            self.vit_id2label,
            self.vit_art_idx,
            self.vit_df_idx,
            self.vit_real_idx,
        )

        # Model 4: CPU ONNX physics/camera gatekeeper (wiltodelta/raiw-source-classify)
        self.raiw_classifier = SourceClassifier.from_pretrained("wiltodelta/raiw-source-classify")
        logger.info("Loaded raiw-source-classify ONNX source gatekeeper.")

    def _autocast_ctx(self):
        """Use float16 autocast when running on CUDA; no-op context on CPU."""
        if self.use_cuda_amp:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _infer_raiw(self, rgb_pil: Image.Image) -> dict[str, Any]:
        """Run raiw-source-classify camera/codec physics classification."""
        rgb = _ensure_rgb_pil(rgb_pil)
        res = self.raiw_classifier.classify(rgb)
        prob = round(min(100.0, max(0.0, float(res.synthetic_probability) * 100.0)), 2)
        return {
            "prob": prob,
            "detected": bool(res.synthetic_detected),
            "label": str(res.label),
            "subfamily": res.version_subfamily,
            "confidence": round(float(res.confidence) * 100.0, 2),
        }

    def _finalize_region_logits(
        self,
        ai_logits: torch.Tensor,
        df_logits: torch.Tensor,
        vit_logits: torch.Tensor,
        rgb_pil: Image.Image,
        view_count: int,
        tag: str,
    ) -> dict[str, Any]:
        """Calibrate averaged logits for one region into label probabilities and ensemble score."""
        ai_raw_probs = torch.softmax(ai_logits, dim=-1)
        df_raw_probs = torch.softmax(df_logits, dim=-1)
        vit_raw_probs = torch.softmax(vit_logits, dim=-1)

        ai_label_probs = _probs_to_label_dict(self.ai_id2label, ai_raw_probs)
        df_label_probs = _probs_to_label_dict(self.df_id2label, df_raw_probs)
        vit_label_probs = _probs_to_label_dict(self.vit_id2label, vit_raw_probs)

        ai_cal_probs = torch.softmax(ai_logits / TEMP_AI_DETECTOR, dim=-1)
        df_cal_probs = torch.softmax(df_logits / TEMP_DEEPFAKE_V1, dim=-1)

        c_ai = round(float(ai_cal_probs[self.ai_pos_idx].item()) * 100.0, 2)
        c_hum = round(float(ai_cal_probs[self.ai_hum_idx].item()) * 100.0, 2)
        c_df = round(float(df_cal_probs[self.df_fake_idx].item()) * 100.0, 2)
        c_df_real = round(float(df_cal_probs[self.df_real_idx].item()) * 100.0, 2)
        # Use exact softmax Artificial + Deepfake probabilities for 3-class ViT (avoid T>1 uniform inflation).
        c_vit_deepfake = round(float(vit_raw_probs[self.vit_df_idx].item()) * 100.0, 2)
        c_vit_combined = round(
            float((vit_raw_probs[self.vit_art_idx] + vit_raw_probs[self.vit_df_idx]).item()) * 100.0,
            2,
        )
        raw_ai_pct = round(float(ai_raw_probs[self.ai_pos_idx].item()) * 100.0, 2)
        raw_df_pct = round(float(df_raw_probs[self.df_fake_idx].item()) * 100.0, 2)

        ensemble = _calibrated_ensemble_score(c_ai, c_df, c_vit_combined)

        logger.info(
            "[%s] views=%d | raw ai=%s df=%s vit=%s | cal(ai=%.2f%%, df=%.2f%%, vit=%.2f%%->%.2f%%, vit_df=%.2f%%) | ensemble=%.2f%% (%s)",
            tag,
            view_count,
            ai_label_probs,
            df_label_probs,
            vit_label_probs,
            c_ai,
            c_df,
            c_vit_combined,
            ensemble["vit_recentered"],
            c_vit_deepfake,
            ensemble["score"],
            ensemble["agreement_status"],
        )

        return {
            "p_ai": c_ai,
            "p_hum": c_hum,
            "p_df": c_df,
            "p_df_real": c_df_real,
            "p_vit_deepfake": c_vit_deepfake,
            "p_vit_combined": c_vit_combined,
            "p_vit_recentered": ensemble["vit_recentered"],
            "raw_pos_probs": {
                "ai_vs_human": raw_ai_pct,
                "deepfake_v1": raw_df_pct,
                "vit_combined": c_vit_combined,
            },
            "raw_label_probs": {
                "ai_vs_human": ai_label_probs,
                "deepfake_v1": df_label_probs,
                "vit_multi": vit_label_probs,
            },
            "fused": ensemble["score"],
            "weighted_raw": ensemble["weighted"],
            "agree_count": ensemble["agree_count"],
            "strong_agree_count": ensemble["strong_agree_count"],
            "agreement_status": ensemble["agreement_status"],
            "laplacian_std": round(_laplacian_std(rgb_pil), 2),
        }

    def _infer_regions_batched(
        self,
        region_items: list[tuple[str, Image.Image, list[Image.Image]]],
        chunk_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Run one batched forward pass per model across all supplied regions and views."""
        if not region_items:
            return []

        flat_pils: list[Image.Image] = []
        slices: list[tuple[str, Image.Image, int, int]] = []
        for tag, orig_pil, views in region_items:
            start = len(flat_pils)
            flat_pils.extend(views)
            end = len(flat_pils)
            slices.append((tag, orig_pil, start, end))

        ai_logits_chunks: list[torch.Tensor] = []
        df_logits_chunks: list[torch.Tensor] = []
        vit_logits_chunks: list[torch.Tensor] = []

        with torch.inference_mode(), self._autocast_ctx():
            for idx in range(0, len(flat_pils), chunk_size):
                batch_pils = flat_pils[idx : idx + chunk_size]
                ai_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=batch_pils, return_tensors="pt").items()}
                df_inputs = {k: v.to(self.device) for k, v in self.df_processor(images=batch_pils, return_tensors="pt").items()}
                vit_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=batch_pils, return_tensors="pt").items()}

                ai_logits_chunks.append(self.ai_model(**ai_inputs).logits.float().cpu())
                df_logits_chunks.append(self.df_model(**df_inputs).logits.float().cpu())
                vit_logits_chunks.append(self.vit_model(**vit_inputs).logits.float().cpu())

        ai_all = torch.cat(ai_logits_chunks, dim=0)
        df_all = torch.cat(df_logits_chunks, dim=0)
        vit_all = torch.cat(vit_logits_chunks, dim=0)

        results: list[dict[str, Any]] = []
        for tag, orig_pil, start, end in slices:
            ai_mean = ai_all[start:end].mean(dim=0)
            df_mean = df_all[start:end].mean(dim=0)
            vit_mean = vit_all[start:end].mean(dim=0)
            results.append(
                self._finalize_region_logits(
                    ai_mean,
                    df_mean,
                    vit_mean,
                    rgb_pil=orig_pil,
                    view_count=(end - start),
                    tag=tag,
                )
            )
        return results

    def _infer_region(self, rgb_pil: Image.Image, tag: str) -> dict[str, Any]:
        """Run aspect-preserving RGB multi-crop inference, log raw label maps, and calibrate scores."""
        views = _build_aspect_preserving_views(rgb_pil)
        return self._infer_regions_batched([(tag, rgb_pil, views)])[0]

    def _infer_perimeter_zones_batched(self, rgb_pil: Image.Image, tag: str) -> dict[str, float]:
        """Extract 5 non-masked zones (center 50% + 4 outer 22% borders) and run one batched AI pass."""
        rgb = _ensure_rgb_pil(rgb_pil)
        w, h = rgb.size
        cx0, cy0 = int(w * 0.25), int(h * 0.25)
        cx1, cy1 = max(cx0 + 32, int(w * 0.75)), max(cy0 + 32, int(h * 0.75))
        bw = max(32, int(w * 0.22))
        bh = max(32, int(h * 0.22))

        raw_zones = [
            ("center_subject", rgb.crop((cx0, cy0, cx1, cy1))),
            ("left_border", rgb.crop((0, 0, bw, h))),
            ("right_border", rgb.crop((w - bw, 0, w, h))),
            ("top_border", rgb.crop((0, 0, w, bh))),
            ("bottom_border", rgb.crop((0, h - bh, w, h))),
        ]

        # Aspect-preserving square fit for each border strip keeps CPU latency at 1 batch of 5 tensors.
        batch_images = [
            ImageOps.fit(crop, (384, 384), method=Image.Resampling.BICUBIC)
            for _, crop in raw_zones
        ]

        inputs = {
            k: v.to(self.device)
            for k, v in self.ai_processor(images=batch_images, return_tensors="pt").items()
        }
        with torch.inference_mode(), self._autocast_ctx():
            logits = self.ai_model(**inputs).logits.float().cpu()
            cal_probs = torch.softmax(logits / TEMP_AI_PERIMETER, dim=-1)

        raw_zone_scores: dict[str, float] = {}
        zone_scores: dict[str, float] = {}
        border_lap_vars: dict[str, float] = {}
        border_edge_ratios: dict[str, float] = {}
        for idx, (zone_name, crop) in enumerate(raw_zones):
            raw_ai_pct = round(float(cal_probs[idx, self.ai_pos_idx].item()) * 100.0, 2)
            raw_zone_scores[zone_name] = raw_ai_pct
            if zone_name == "center_subject":
                zone_scores[zone_name] = raw_ai_pct
                continue

            crop_gray_u8 = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(crop_gray_u8, cv2.CV_64F).var())
            canny = cv2.Canny(crop_gray_u8, 60, 150)
            edge_ratio = float(np.count_nonzero(canny)) / float(max(1, canny.size))
            border_lap_vars[zone_name] = round(lap_var, 1)
            border_edge_ratios[zone_name] = round(edge_ratio, 4)
            # Exclude low-texture walls, ceilings, marble counters, and bokeh (lap_var < 85 or edge_ratio < 0.035).
            if lap_var < 85.0 or edge_ratio < 0.035:
                zone_scores[zone_name] = 0.0
            else:
                zone_scores[zone_name] = raw_ai_pct

        logger.info(
            "[%s:perimeter_batch] raw=%s lap_var=%s edge_ratio=%s filtered=%s",
            tag,
            raw_zone_scores,
            border_lap_vars,
            border_edge_ratios,
            zone_scores,
        )
        return zone_scores

    def _detect_face_regions(self, rgb_pil: Image.Image, image_rgb: np.ndarray) -> dict[str, Any]:
        """Separate image into tight Face ROI and square/near-square Background patches outside the face."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        faces = ()
        if not self.face_cascade.empty():
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
            )

        face_detected = len(faces) > 0
        if face_detected:
            fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            fx, fy, fw, fh = int(fx), int(fy), int(fw), int(fh)
        else:
            side = int(min(w, h) * 0.45)
            fw = side
            fh = side
            fx = (w - fw) // 2
            fy = max(0, int(h * 0.18))

        # Extract TWO face crops when a face is detected:
        # 1) inner_face_crop (+5% margin): eyes, nose, mouth, and cheeks (avoids phones/hands in mirror selfies)
        # 2) boundary_face_crop (+22% margin): covers jawline, chin, cheeks, and hairline blending seams
        in_pad_x = int(fw * 0.05)
        in_pad_y = int(fh * 0.05)
        ix0 = max(0, fx - in_pad_x)
        iy0 = max(0, fy - in_pad_y)
        ix1 = min(w, fx + fw + in_pad_x)
        iy1 = min(h, fy + fh + in_pad_y)
        inner_face_crop = rgb.crop((ix0, iy0, max(ix0 + 48, ix1), max(iy0 + 48, iy1)))

        pad_x = int(fw * 0.22)
        pad_y = int(fh * 0.22)
        rx0 = max(0, fx - pad_x)
        ry0 = max(0, fy - pad_y)
        rx1 = min(w, fx + fw + pad_x)
        ry1 = min(h, fy + fh + pad_y)
        boundary_face_crop = rgb.crop((rx0, ry0, max(rx0 + 48, rx1), max(ry0 + 48, ry1)))

        patch_side = max(64, int(min(w, h) * 0.36))
        bg_crops: dict[str, Image.Image] = {
            "top_left": rgb.crop((0, 0, patch_side, patch_side)),
            "top_right": rgb.crop((w - patch_side, 0, w, patch_side)),
            "bottom_left": rgb.crop((0, h - patch_side, patch_side, h)),
            "bottom_right": rgb.crop((w - patch_side, h - patch_side, w, h)),
        }

        cy = h // 2
        if fx >= 72:
            side_l = min(fx, int(h * 0.48))
            ly0 = max(0, cy - side_l // 2)
            bg_crops["left_square"] = rgb.crop((0, ly0, side_l, ly0 + side_l))
        right_margin = w - (fx + fw)
        if right_margin >= 72:
            side_r = min(right_margin, int(h * 0.48))
            ry_side = max(0, cy - side_r // 2)
            bg_crops["right_square"] = rgb.crop((w - side_r, ry_side, w, ry_side + side_r))

        face_crop_gray = cv2.cvtColor(np.asarray(boundary_face_crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        face_lap_sharpness = round(float(cv2.Laplacian(face_crop_gray, cv2.CV_64F).var()), 2)
        face_min_px = int(min(fw, fh))
        face_area_ratio = round((fw * fh) / float(max(1, w * h)), 5)
        is_small_or_distant_face = (not face_detected) or (face_min_px < 120) or (face_area_ratio < 0.045)
        if not face_detected:
            face_weight = 0.25
        elif is_small_or_distant_face:
            face_weight = round(max(0.20, min(1.0, (face_min_px - 40.0) / 80.0)), 3)
        else:
            face_weight = 1.0

        return {
            "face_detected": face_detected,
            "face_box": (fx, fy, fx + fw, fy + fh),
            "face_box_px": [fx, fy, fx + fw, fy + fh] if face_detected else None,
            "face_min_px": face_min_px if face_detected else 0,
            "face_area_ratio": face_area_ratio if face_detected else 0.0,
            "face_lap_sharpness": face_lap_sharpness,
            "is_small_or_distant_face": is_small_or_distant_face,
            "face_weight": face_weight,
            "inner_face_roi_box": (ix0, iy0, ix1, iy1),
            "face_roi_box": (rx0, ry0, rx1, ry1),
            "inner_face_crop": inner_face_crop,
            "boundary_face_crop": boundary_face_crop,
            "face_crop": boundary_face_crop,
            "bg_crops": bg_crops,
        }

    def score_frames_batched(self, frame_pils: list[Image.Image], label_prefix: str = "frame") -> list[dict[str, Any]]:
        """Score extracted video frames using batched PyTorch inference + parallel raiw checks."""
        if not frame_pils:
            return []

        norm_pils = [_ensure_rgb_pil(p) for p in frame_pils]
        raiw_futures = [self._executor.submit(self._infer_raiw, p) for p in norm_pils]

        region_items = [
            (f"{label_prefix}:f{idx}", pil, _build_aspect_preserving_views(pil))
            for idx, pil in enumerate(norm_pils)
        ]
        if "_infer_region" in self.__dict__:
            region_results = [self._infer_region(pil, tag=f"{label_prefix}:f{idx}") for idx, pil in enumerate(norm_pils)]
        else:
            region_results = self._infer_regions_batched(region_items, chunk_size=8)

        results: list[dict[str, Any]] = []
        for idx, res in enumerate(region_results):
            raiw_res = raiw_futures[idx].result()
            raiw_prob = raiw_res["prob"]
            raiw_positive = bool(raiw_res["detected"])
            cons_scores = sorted((res["p_ai"], res["p_df"], res["p_vit_recentered"]), reverse=True)
            max_cons = cons_scores[0]
            second_cons = cons_scores[1]
            unanimous_avg = (cons_scores[0] + cons_scores[1] + cons_scores[2]) / 3.0

            if raiw_positive:
                frame_score = max(res["fused"], 0.45 * raiw_prob + 0.55 * max_cons, 72.0)
            elif second_cons >= 68.0 or unanimous_avg >= 72.0:
                frame_score = max(72.0, 0.60 * max_cons + 0.40 * second_cons)
            elif second_cons >= 52.0:
                frame_score = min(58.0, max(42.0, 42.0 + (second_cons - 52.0) * 0.8))
            else:
                low_two = (cons_scores[1] + cons_scores[2]) * 0.5
                frame_score = min(35.5, low_two)

            results.append(
                {
                    "score": round(min(98.5, max(0.0, frame_score)), 2),
                    "siglip_score": res["p_df"],
                    "ai_detector_score": res["p_ai"],
                    "vit_ai_score": res["p_vit_combined"],
                    "raiw_source_score": raiw_prob,
                }
            )
        return results

    def score_single_image(self, rgb_pil: Image.Image, tag: str = "frame") -> dict[str, Any]:
        """Calibrated multi-model scoring for individual video frames with raiw protection."""
        return self.score_frames_batched([rgb_pil], label_prefix=tag)[0]

    def analyze_image_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        include_visuals: bool = True,
        visual_fn: Callable[[np.ndarray, str], tuple[str, dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Execute unified deterministic analysis on raw image bytes."""
        return analyze_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=include_visuals,
            detector=self,
            visual_fn=visual_fn,
        )

    def analyze_image_spatial(
        self,
        rgb_pil: Image.Image,
        image_rgb: np.ndarray,
        provenance: dict[str, Any],
        label: str = "image",
        is_video: bool = False,
        sha256_hash: str | None = None,
        fast_mode: bool = False,
    ) -> dict[str, Any]:
        """Run 2-stage batched 4-detector spatial analysis with consensus gating and LRU cache."""
        using_monkeypatched_hooks = ("_infer_region" in self.__dict__) or ("_infer_raiw" in self.__dict__)
        cache_key = (DETECTOR_LOGIC_VERSION, sha256_hash) if (sha256_hash and not using_monkeypatched_hooks) else None

        if cache_key is not None:
            with self._cache_lock:
                cached = self._result_cache.get(cache_key)
                if cached is not None:
                    self._result_cache.move_to_end(cache_key)
                    logger.info("CACHE_HIT label=%s", label)
                    return copy.deepcopy(cached)

        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        rgb, arr = _downscale_for_analysis(rgb, arr, max_side=MAX_ANALYSIS_LONG_SIDE)
        regions = self._detect_face_regions(rgb, arr)

        # Stage 1 (Fast Core): overlap raiw + OpenCV diagnostics in background threads with 1 batched HF pass.
        if "_infer_raiw" in self.__dict__:
            raiw_future = None
        else:
            raiw_future = self._executor.submit(self._infer_raiw, rgb)
        opencv_future = self._executor.submit(_compute_opencv_diagnostics, arr, regions["face_box"])

        if "_infer_region" in self.__dict__:
            global_res = self._infer_region(rgb, tag=f"{label}:global")
            face_inner_res = self._infer_region(regions["inner_face_crop"], tag=f"{label}:face_inner")
            face_res = self._infer_region(regions["boundary_face_crop"], tag=f"{label}:face_boundary")
        else:
            stage1_items = [
                (f"{label}:global", rgb, _build_aspect_preserving_views(rgb, max_views=3)),
                (
                    f"{label}:face_inner",
                    regions["inner_face_crop"],
                    _build_aspect_preserving_views(regions["inner_face_crop"], max_views=1),
                ),
                (
                    f"{label}:face_boundary",
                    regions["boundary_face_crop"],
                    _build_aspect_preserving_views(regions["boundary_face_crop"], max_views=1),
                ),
            ]
            global_res, face_inner_res, face_res = self._infer_regions_batched(stage1_items, chunk_size=8)

        raiw_res = self._infer_raiw(rgb) if raiw_future is None else raiw_future.result()
        raiw_prob = raiw_res["prob"]
        opencv_diag = opencv_future.result()
        ela_metrics = opencv_diag["ela_metrics"]
        fft_high_low = opencv_diag["fft_high_low"]
        fft_dev = opencv_diag["fft_dev"]
        perimeter_forensics = opencv_diag["perimeter_forensics"]

        oem_exif_info = provenance.get("oem_camera_exif") or {}
        oem_exif_intact = bool(oem_exif_info.get("intact"))
        exif_make = (oem_exif_info.get("make") or "").strip()
        exif_model = (oem_exif_info.get("model") or "").strip()
        exif_status = (
            f"Intact ({f'{exif_make} {exif_model}'.strip() or 'OEM Camera'})"
            if oem_exif_intact
            else "Missing / Stripped"
        )
        # Soft prior only (never an absolute bypass): intact OEM camera EXIF raises consensus bars slightly.
        exif_shift = 5.0 if oem_exif_intact else 0.0

        # raiw = unknown / synthetic_detected==False is strictly NEUTRAL (inconclusive), never proof of authentic camera.
        raiw_positive = bool(raiw_res["detected"])
        raiw_label_str = str(raiw_res["subfamily"] or raiw_res["label"] or "unknown").strip()
        raiw_status = (
            f"AI ({raiw_label_str})"
            if raiw_positive
            else ("Inconclusive / Unknown" if raiw_label_str.lower() in ("unknown", "", "none") else raiw_label_str)
        )
        boundary_ela_ratio = float(ela_metrics["boundary_ela_ratio"])
        norm_ela_seam = float(ela_metrics.get("fg_bg_ela_norm_diff", 0.0)) >= 0.14
        # Elevated contour ELA (> 1.18) or extreme low-ratio paired with texture-normalized seam indicates editing;
        # natural blurred/wall portraits naturally have contour_ela <= interior_ela (ratio <= 1.18).
        boundary_ela_uniform = (boundary_ela_ratio <= 1.18) and (not norm_ela_seam)
        boundary_ela_seam = (boundary_ela_ratio > 1.18) or (
            0.0 < boundary_ela_ratio < 0.85 and norm_ela_seam
        )

        # Evaluate BOTH inner (+5%) and boundary (+22%) crops with BOTH deepfake models:
        # prithivMLmods/deepfake-detector-model-v1 + AI-vs-Deepfake-vs-Real.Deepfake.
        inner_df_siglip = face_inner_res["p_df"]
        bound_df_siglip = face_res["p_df"]
        inner_vit_df = face_inner_res["p_vit_deepfake"]
        bound_vit_df = face_res["p_vit_deepfake"]

        # Weight inner face slightly higher so chin/hand/phone edges in mirror selfies don't dominate.
        face_df_siglip = round(
            0.60 * inner_df_siglip + 0.40 * bound_df_siglip
            if inner_df_siglip < 65.0
            else max(inner_df_siglip, 0.55 * inner_df_siglip + 0.45 * bound_df_siglip),
            2,
        )
        face_vit_df = round(
            0.60 * inner_vit_df + 0.40 * bound_vit_df
            if inner_vit_df < 50.0
            else max(inner_vit_df, 0.55 * inner_vit_df + 0.45 * bound_vit_df),
            2,
        )
        global_df_siglip = global_res["p_df"]
        face_vit_df_cal = _recenter_score(face_vit_df, baseline=28.0, base_floor=10.0)
        face_df_weighted = round(0.65 * face_df_siglip + 0.35 * face_vit_df_cal, 2)

        face_min_px = int(regions.get("face_min_px", 0))
        face_area_ratio = float(regions.get("face_area_ratio", 0.0))
        is_small_or_distant_face = bool(regions.get("is_small_or_distant_face", False))
        face_weight = float(regions.get("face_weight", 1.0))

        # Require genuine multi-signal consensus before confirming Face-Swap Deepfake;
        # small/distant faces (< 120px or < 4.5% area) cannot confirm face-swap alone.
        deepfake_two_model_agree = (
            (not is_small_or_distant_face)
            and face_df_siglip >= (75.0 + exif_shift)
            and face_vit_df >= (55.0 + exif_shift)
        )
        single_model_seam_corroborated = (
            (not is_small_or_distant_face)
            and (face_df_siglip >= (85.0 + exif_shift) or face_vit_df >= (85.0 + exif_shift))
            and (boundary_ela_seam or raiw_positive)
        )
        exifless_face_deepfake = (
            (not is_small_or_distant_face)
            and (not oem_exif_intact)
            and (face_df_siglip >= 75.0 or global_df_siglip >= 80.0)
            and (
                face_vit_df >= 45.0
                or global_res["p_ai"] >= 50.0
                or boundary_ela_seam
                or raiw_positive
            )
        )
        face_deepfake_confirmed = regions["face_detected"] and (
            deepfake_two_model_agree or single_model_seam_corroborated or exifless_face_deepfake
        )

        if face_deepfake_confirmed:
            face_df_specialist = round(
                max(
                    face_df_weighted,
                    0.82 * face_df_siglip + 0.18 * max(face_vit_df, global_df_siglip),
                ),
                2,
            )
            face_synthetic_score = round(max(face_res["fused"], face_inner_res["fused"], face_df_specialist), 2)
        elif face_df_weighted < 30.0 and regions["face_detected"]:
            face_df_specialist = face_df_weighted
            best_face_fused = min(face_inner_res["fused"], face_res["fused"]) if inner_df_siglip < 40.0 else face_res["fused"]
            face_synthetic_score = round(min(best_face_fused, 0.60 * face_df_specialist + 0.40 * best_face_fused), 2)
        else:
            face_df_specialist = face_df_weighted
            face_synthetic_score = round(0.55 * face_inner_res["fused"] + 0.45 * face_res["fused"], 2)

        weighted_face_siglip = round(face_df_siglip * face_weight, 2) if is_small_or_distant_face else face_df_siglip
        weighted_face_score = round(face_synthetic_score * face_weight, 2) if is_small_or_distant_face else face_synthetic_score
        global_synthetic_score = global_res["fused"]

        provenance_override = bool(provenance.get("provenance_ai_detected"))
        c2pa_meta = provenance.get("c2pa") or {}
        verified_authentic_c2pa_camera = bool(
            c2pa_meta.get("has_manifest")
            and (not provenance_override)
            and (not c2pa_meta.get("validation_errors"))
        )
        siglip_full_or_face = round(max(global_res["p_df"], face_df_siglip), 2)
        unanimous_full_frame_ai = (
            (not verified_authentic_c2pa_camera)
            and (global_res["p_ai"] >= 80.0)
            and (global_res["p_df"] >= 80.0 or siglip_full_or_face >= 80.0)
        )
        outpaint_seam_score = float(perimeter_forensics["outpaint_seam_score"])

        # Stage 2 Early Exit: skip 5-zone perimeter and corner-background batch passes when Stage 1 is conclusive.
        stage1_full_ai_dual = (
            (not verified_authentic_c2pa_camera)
            and (global_res["p_ai"] >= 80.0)
            and (raiw_prob >= 80.0)
            and (face_res["p_ai"] >= 80.0)
        )
        stage1_clear_faceswap = (
            face_deepfake_confirmed
            and face_synthetic_score >= 75.0
            and global_res["p_ai"] < 45.0
            and not (oem_exif_intact and (not raiw_positive) and fft_dev < 25.0 and boundary_ela_uniform and not deepfake_two_model_agree)
        )
        stage1_clean_authentic = (
            (not provenance_override)
            and (not raiw_positive)
            and (global_res["p_ai"] < 20.0)
            and (global_res["p_df"] < 20.0)
            and (face_df_siglip < 20.0)
            and (global_res["p_vit_recentered"] < 20.0)
            and (face_synthetic_score < 20.0)
            and (not boundary_ela_seam)
            and (not norm_ela_seam)
            and (outpaint_seam_score < 28.0)
        )
        stage2_skipped = (not using_monkeypatched_hooks) and (
            unanimous_full_frame_ai or stage1_full_ai_dual or stage1_clear_faceswap or stage1_clean_authentic
        )

        bg_results: dict[str, dict[str, Any]] = {}
        weighted_bg_scores: list[float] = []
        bg_lap_values: list[float] = []

        ignored_low_texture_strips: list[str] = list(
            perimeter_forensics.get("ignored_low_texture_strips") or []
        )

        if stage2_skipped:
            if unanimous_full_frame_ai or stage1_full_ai_dual:
                baseline_border = round(global_res["p_ai"], 2)
                raw_background_score = round(max(global_res["p_ai"], raiw_prob), 2)
            elif stage1_clear_faceswap:
                baseline_border = round(min(14.0, global_res["p_ai"]), 2)
                raw_background_score = round(min(35.0, 0.5 * raiw_prob + 0.5 * global_res["p_ai"]), 2)
            else:
                baseline_border = round(min(12.0, global_res["p_ai"]), 2)
                raw_background_score = round(min(18.0, 0.5 * raiw_prob + 0.5 * global_res["p_ai"]), 2)

            perimeter_zones = {
                "center_subject": baseline_border,
                "left_border": baseline_border,
                "right_border": baseline_border,
                "top_border": baseline_border,
                "bottom_border": baseline_border,
            }
            center_subject_score = perimeter_zones["center_subject"]
            border_ai_list = [
                perimeter_zones["left_border"],
                perimeter_zones["right_border"],
                perimeter_zones["top_border"],
                perimeter_zones["bottom_border"],
            ]
            all_borders_under_15 = all(s < 15.0 for s in border_ai_list)
            sorted_borders = sorted(border_ai_list, reverse=True)
            perimeter_ai_score = round((sorted_borders[0] + sorted_borders[1]) * 0.5, 2)
            textured_strips_ge_80 = 0
            ela_seam_corroborated = False
            seam_elevated = False
            background_ensemble = raw_background_score
        else:
            perimeter_zones = self._infer_perimeter_zones_batched(rgb, tag=label)

            def _score_bg_crop(bg_name: str, bg_crop_pil: Image.Image, bg_res: dict[str, Any]) -> None:
                crop_gray_u8 = cv2.cvtColor(np.asarray(bg_crop_pil, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
                c_lap_var = float(cv2.Laplacian(crop_gray_u8, cv2.CV_64F).var())
                c_edges = cv2.Canny(crop_gray_u8, 60, 150)
                c_edge_ratio = float(np.count_nonzero(c_edges)) / float(max(1, c_edges.size))
                is_flat_bg = (c_lap_var < 85.0) or (c_edge_ratio < 0.035)
                weighted_bg = 0.0 if is_flat_bg else round(bg_res["fused"], 2)
                bg_res["laplacian_var"] = round(c_lap_var, 2)
                bg_res["edge_ratio"] = round(c_edge_ratio, 4)
                bg_res["is_low_texture"] = is_flat_bg
                bg_res["weighted_bg_score"] = weighted_bg
                bg_results[bg_name] = bg_res
                bg_lap_values.append(bg_res["laplacian_std"])
                if not is_flat_bg:
                    weighted_bg_scores.append(weighted_bg)

            if "_infer_region" in self.__dict__:
                for bg_name, bg_img in regions["bg_crops"].items():
                    bg_res = self._infer_region(bg_img, tag=f"{label}:bg_{bg_name}")
                    _score_bg_crop(bg_name, bg_img, bg_res)
            else:
                bg_entries = list(regions["bg_crops"].items())
                bg_items = [
                    (f"{label}:bg_{bg_name}", bg_img, _build_aspect_preserving_views(bg_img, max_views=1))
                    for bg_name, bg_img in bg_entries
                ]
                batched_bg_res = self._infer_regions_batched(bg_items, chunk_size=8)
                for (bg_name, bg_img), bg_res in zip(bg_entries, batched_bg_res):
                    _score_bg_crop(bg_name, bg_img, bg_res)

            sorted_bg = sorted(weighted_bg_scores, reverse=True)
            background_ensemble = (
                (sorted_bg[0] + sorted_bg[1]) * 0.5
                if len(sorted_bg) >= 2
                else (sorted_bg[0] if sorted_bg else 0.0)
            )

            center_subject_score = perimeter_zones["center_subject"]
            for strip_name in ("left_border", "right_border", "top_border", "bottom_border"):
                if perimeter_zones.get(strip_name, 0.0) == 0.0 and strip_name not in ignored_low_texture_strips:
                    # Only record as low texture if perimeter_forensics or batch filter flagged it
                    if strip_name in (perimeter_forensics.get("ignored_low_texture_strips") or []):
                        ignored_low_texture_strips.append(strip_name)
                if strip_name in ignored_low_texture_strips:
                    perimeter_zones[strip_name] = 0.0

            textured_border_scores = [
                perimeter_zones[k]
                for k in ("left_border", "right_border", "top_border", "bottom_border")
                if k not in ignored_low_texture_strips
            ]
            textured_strips_ge_80 = sum(1 for s in textured_border_scores if s >= 80.0)
            all_borders_under_15 = all(s < 15.0 for s in textured_border_scores)
            sorted_borders = sorted(textured_border_scores or [0.0, 0.0], reverse=True)
            perimeter_ai_score = round(
                (sorted_borders[0] + sorted_borders[1]) * 0.5 if len(sorted_borders) >= 2 else sorted_borders[0],
                2,
            )

            ela_seam_corroborated = (
                norm_ela_seam
                or boundary_ela_seam
                or (outpaint_seam_score >= 34.0 and not (oem_exif_intact and not raiw_positive))
            ) and (len(ignored_low_texture_strips) < 4)
            seam_elevated = (outpaint_seam_score >= 34.0 and len(ignored_low_texture_strips) < 4) or ela_seam_corroborated

            bg_with_perimeter = (
                0.55 * background_ensemble + 0.45 * perimeter_ai_score
                if seam_elevated
                else background_ensemble
            )
            raw_background_score = round(max(background_ensemble, bg_with_perimeter), 2)

        # Four independent detector signals: raiw-source-classify + 3 HuggingFace models
        image_ai_peak = max(global_res["p_ai"], face_inner_res["p_ai"], face_res["p_ai"])
        image_df_peak = round(max(global_res["p_df"], face_df_siglip), 2)
        image_vit_peak = round(max(global_res["p_vit_recentered"], face_inner_res["p_vit_recentered"], face_res["p_vit_recentered"]), 2)
        hf_consensus_bar = 72.0 if oem_exif_intact else 65.0
        hf_ge_65 = sum(1 for s in (image_ai_peak, image_df_peak, image_vit_peak) if s >= hf_consensus_bar)
        hf_global_ge_65 = sum(
            1
            for s in (global_res["p_ai"], global_res["p_df"], global_res["p_vit_recentered"])
            if s >= hf_consensus_bar
        )

        provenance_scope = provenance.get("provenance_scope", "none")

        # Require multi-model agreement: >=2 independent detectors >= bar including raiw,
        # OR strong 3-way consensus across all 3 HF models, OR unanimous full-frame AI.
        full_ai_consensus = (
            unanimous_full_frame_ai
            or raiw_positive
            or (hf_global_ge_65 == 3)
        )

        # Real-Camera Consistency Guard: STRICTLY requires intact native OEM camera EXIF (Make, Model, Exposure)
        # so mirror selfies with authentic ISP headers stay protected while EXIF-less dataset deepfakes are never suppressed.
        real_camera_consistency_guard = (
            oem_exif_intact
            and (not unanimous_full_frame_ai)
            and (not raiw_positive)
            and global_res["p_ai"] < 40.0
            and fft_dev < 25.0
            and all_borders_under_15
            and boundary_ela_uniform
            and not deepfake_two_model_agree
        )

        # Heavily dampen single-model / smartphone flash / night-mode / mirror-selfie false-positive spikes
        # ONLY when intact OEM camera EXIF is present (never dampen EXIF-less images or raiw-positive detections).
        if unanimous_full_frame_ai or raiw_positive or global_res["p_ai"] >= 75.0 or (not oem_exif_intact):
            dampen_factor = 1.0
            dampened_global = global_synthetic_score
            dampened_face = weighted_face_score
            dampened_bg = raw_background_score
        elif real_camera_consistency_guard:
            dampen_factor = 0.25 + 0.15 * (raiw_prob / 35.0)
            dampened_global = round(
                min(global_synthetic_score, (0.60 * global_synthetic_score + 0.40 * raiw_prob) * dampen_factor),
                2,
            )
            dampened_face = round(weighted_face_score * dampen_factor, 2)
            dampened_bg = round(raw_background_score * dampen_factor, 2)
        elif oem_exif_intact and (not raiw_positive) and hf_ge_65 < 2 and not face_deepfake_confirmed:
            dampen_factor = (0.35 + 0.30 * (raiw_prob / 35.0)) * 0.88
            dampened_global = round(
                min(global_synthetic_score, (0.60 * global_synthetic_score + 0.40 * raiw_prob) * dampen_factor),
                2,
            )
            dampened_face = round(weighted_face_score * dampen_factor, 2)
            dampened_bg = round(
                raw_background_score * (dampen_factor if not seam_elevated else 0.85),
                2,
            )
        elif oem_exif_intact and face_deepfake_confirmed and (not raiw_positive):
            # Whole-frame camera/codec check looks authentic because only the inner face was swapped;
            # keep tight-face deepfake score un-dampened while preserving authentic background calibration.
            dampen_factor = 1.0
            dampened_global = global_synthetic_score
            dampened_face = weighted_face_score
            bg_dampen = 0.35 + 0.30 * (raiw_prob / 35.0)
            dampened_bg = round(raw_background_score * (bg_dampen if not seam_elevated else 0.85), 2)
        else:
            dampen_factor = 1.0
            dampened_global = global_synthetic_score
            dampened_face = weighted_face_score
            dampened_bg = raw_background_score

        background_synthetic_score = dampened_bg
        effective_face_score = dampened_face
        effective_global_score = dampened_global

        # v2.4.0 Calibrated Signals & Strict Texture/Resolution Guards
        full_image_ai = round(global_res["p_ai"], 2)
        deepfake_siglip = round(max(global_res["p_df"], weighted_face_siglip), 2)
        ai_vs_df_synthetic = round(global_res["p_vit_combined"], 2)
        vit_consensus = round(global_res["p_vit_recentered"], 2)
        face_ai = round(effective_face_score, 2)
        border_ai = round(
            max(
                [0.0]
                + [
                    perimeter_zones[k]
                    for k in ("left_border", "right_border", "top_border", "bottom_border")
                    if k not in ignored_low_texture_strips
                ]
                + ([background_ensemble] if len(ignored_low_texture_strips) < 4 else [])
            ),
            2,
        )

        border_ela_delta = float(perimeter_forensics.get("max_ela_mean_diff", 0.0))
        classical_seam_confirmed = (
            outpaint_seam_score >= 34.0
            and (norm_ela_seam or boundary_ela_seam or border_ela_delta >= 0.45)
        )
        textured_bg_anomaly = (textured_strips_ge_80 >= 2) and classical_seam_confirmed

        whole_sorted = sorted([full_image_ai, global_res["p_df"], vit_consensus], reverse=True)
        primary_sorted = sorted([full_image_ai, deepfake_siglip, vit_consensus], reverse=True)
        two_whole_ge_70 = whole_sorted[1] >= 70.0
        two_primary_ge_68 = (whole_sorted[1] >= 70.0) if is_small_or_distant_face else (primary_sorted[1] >= 68.0)

        crisp_closeup_deepfake = (
            regions["face_detected"]
            and (face_min_px >= 140)
            and (not real_camera_consistency_guard)
            and (face_ai >= 78.0)
            and (deepfake_two_model_agree or boundary_ela_seam or exifless_face_deepfake or face_vit_df >= 45.0)
        )

        # Partial AI-Edited (50%-69%) strict triggers
        strict_partial_bg = (face_ai < 40.0) and textured_bg_anomaly
        strict_partial_faceswap = (
            regions["face_detected"]
            and (face_min_px >= 120)
            and (not real_camera_consistency_guard)
            and ((face_ai - border_ai) >= 45.0)
            and (deepfake_two_model_agree or boundary_ela_seam or face_vit_df >= 45.0)
        )

        # Likely AI-Generated (>= 72%): raiw match, >=2 primary >=68% (whole >=70% for tiny faces), or crisp face >=78%
        multi_model_ai_likely = raiw_positive or two_primary_ge_68 or crisp_closeup_deepfake

        # Suspicious / Needs Review (42%-58%): >=2 independent signals >= 52%
        independent_signals = [full_image_ai, deepfake_siglip, vit_consensus]
        if (not is_small_or_distant_face) and (deepfake_siglip < 52.0):
            independent_signals.append(face_ai)
        signals_ge_52 = sum(1 for s in independent_signals if s >= 52.0)
        suspicious_needs_review = (not multi_model_ai_likely) and (signals_ge_52 >= 2)

        # Verdict Cascade (Provenance -> Strict Partial -> Likely AI >=72% -> Suspicious 42-58% -> Likely Authentic <36%)
        if provenance_override and provenance_scope == "composite_ai":
            verdict = "Partially Manipulated / AI-Edited"
            manipulation_type = f"Composite AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            natural_comp = 0.45 * background_synthetic_score + 0.35 * global_synthetic_score + 0.20 * raiw_prob
            synthetic_probability = round(min(69.0, max(50.0, natural_comp)), 2)
        elif provenance_override:
            verdict = "Manipulated / Fully AI-Generated"
            manipulation_type = f"Verified AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            synthetic_probability = round(
                max(95.0, 0.4 * global_synthetic_score + 0.3 * weighted_face_score + 0.3 * raiw_prob),
                2,
            )
        elif strict_partial_bg:
            verdict = "Partially Manipulated / AI-Edited"
            manipulation_type = (
                "AI Frame Extension / Outpainting"
                if (perimeter_ai_score - center_subject_score >= 15.0)
                else "AI Background Replacement (Face Preserved)"
            )
            dominant = max(perimeter_ai_score, border_ai, background_synthetic_score)
            natural_partial = 0.55 * dominant + 0.25 * global_synthetic_score + 0.20 * min(100.0, outpaint_seam_score + 20.0)
            synthetic_probability = round(min(69.0, max(50.0, natural_partial)), 2)
        elif strict_partial_faceswap and not crisp_closeup_deepfake:
            verdict = "Partially Manipulated / AI-Edited"
            manipulation_type = "Facial Manipulation / Swap"
            natural_swap = 0.65 * face_ai + 0.35 * max(face_df_specialist, face_vit_df)
            synthetic_probability = round(min(69.0, max(50.0, natural_swap)), 2)
        elif multi_model_ai_likely:
            if crisp_closeup_deepfake and not (raiw_positive or two_whole_ge_70):
                verdict = "Manipulated / Deepfake Detected"
                manipulation_type = "Face-Swap Deepfake (Face Manipulated)"
            else:
                verdict = "Manipulated / Fully AI-Generated"
                manipulation_type = (
                    f"Synthetic Pipeline Detected ({raiw_label_str})"
                    if raiw_positive and primary_sorted[0] < 68.0
                    else "Full-Frame AI Generation"
                )
            flagged_pool = sorted(
                [
                    s
                    for s in (
                        full_image_ai,
                        deepfake_siglip,
                        vit_consensus,
                        raiw_prob if raiw_positive else 0.0,
                        face_ai if crisp_closeup_deepfake else 0.0,
                    )
                    if s > 0.0
                ],
                reverse=True,
            )
            top_flag = flagged_pool[0] if flagged_pool else primary_sorted[0]
            sec_flag = flagged_pool[1] if len(flagged_pool) > 1 else primary_sorted[1]
            weighted_flagged = 0.60 * top_flag + 0.40 * sec_flag
            synthetic_probability = round(min(98.5, max(72.0, weighted_flagged)), 2)
        elif suspicious_needs_review:
            verdict = "Suspicious / Needs Review"
            manipulation_type = "Moderate Multi-Signal Anomalies"
            top_two = sorted(independent_signals, reverse=True)[:2]
            avg_two = (top_two[0] + top_two[1]) * 0.5
            scaled_susp = 42.0 + min(16.0, max(0.0, (avg_two - 52.0) * 0.65))
            synthetic_probability = round(min(58.0, max(42.0, scaled_susp)), 2)
        else:
            verdict = "Authentic"
            manipulation_type = "None Detected"
            # Exclude noisy isolated outlier / low-texture walls / tiny-face spikes so real selfies stay < 36%
            low_two_mean = (primary_sorted[1] + primary_sorted[2]) * 0.5
            safe_face = min(face_ai, 32.0) if (is_small_or_distant_face or face_ai < 48.0) else face_ai
            safe_border = min(border_ai, 32.0) if not textured_bg_anomaly else border_ai
            natural_authentic = (
                0.40 * safe_face
                + 0.40 * min(low_two_mean, 34.0)
                + 0.20 * safe_border
            )
            if real_camera_consistency_guard:
                natural_authentic = min(natural_authentic, 28.0)
            synthetic_probability = round(min(35.5, max(0.0, natural_authentic)), 2)

        forensic_summary = build_forensic_summary(
            verdict=verdict,
            manipulation_type=manipulation_type,
            synthetic_probability=synthetic_probability,
            face_score=effective_face_score,
            background_score=background_synthetic_score,
            center_subject_score=center_subject_score,
            perimeter_zones=perimeter_zones,
            perimeter_forensics=perimeter_forensics,
            ela_metrics=ela_metrics,
            fft_high_low=fft_high_low,
            provenance=provenance,
            is_video=is_video,
        )

        simple_checks = build_simple_checks(
            verdict=verdict,
            manipulation_type=manipulation_type,
            global_ai=global_res["p_ai"],
            face_score=effective_face_score,
            background_score=background_synthetic_score,
            perimeter_score=perimeter_ai_score,
            provenance=provenance,
            face_deepfake_score=face_df_specialist,
            face_min_px=face_min_px,
            textured_bg_anomaly=textured_bg_anomaly,
        )

        audit_log = {
            "label": label,
            "ateeqq": global_res["p_ai"],
            "deepfake_v1": global_res["p_df"],
            "ai_vs_df_vs_real": global_res["p_vit_combined"],
            "raiw_source_classify": raiw_prob,
            "raiw_detected": raiw_res["detected"],
            "raiw_source": raiw_res["subfamily"] or raiw_res["label"],
            "face": effective_face_score,
            "background": background_synthetic_score,
            "perimeter": perimeter_ai_score,
            "seam_score": outpaint_seam_score,
            "dampen_factor": round(dampen_factor, 3),
            "stage2_skipped": stage2_skipped,
            "verdict": verdict,
            "final_score": synthetic_probability,
        }
        logger.info("SCAN_RAW_AUDIT %s", json.dumps(audit_log, separators=(",", ":")))

        model_agree_total = sum(
            1
            for s in (raiw_prob, image_ai_peak, image_df_peak, image_vit_peak)
            if s >= 50.0
        )

        signal_breakdown = {
            "provenance_status": provenance.get("status_label", "No Manifest / Stripped"),
            "provenance_ai_detected": provenance_override,
            "provenance_tool": provenance.get("source_tool"),
            "manipulation_type": manipulation_type,
            "face_detected": regions["face_detected"],
            "stage2_skipped": stage2_skipped,
            "face_synthetic_score": effective_face_score,
            "background_synthetic_score": background_synthetic_score,
            "global_synthetic_score": effective_global_score,
            "center_subject_score": center_subject_score,
            "perimeter_ai_score": perimeter_ai_score,
            "outpaint_seam_score": outpaint_seam_score,
            "perimeter_zones": perimeter_zones,
            "ai_detector_score": full_image_ai,
            "siglip_score": deepfake_siglip,
            "face_deepfake_score": face_df_specialist,
            "vit_ai_score": ai_vs_df_synthetic,
            "raiw_source_score": raiw_prob,
            "raiw_detected": raiw_positive,
            "raiw_source_label": raiw_label_str,
            "raiw_status": raiw_status,
            "exif_status": exif_status,
            "raw_model_scores": {
                "full_image_ai": global_res["raw_pos_probs"]["ai_vs_human"],
                "deepfake_siglip": round(
                    max(
                        global_res["raw_pos_probs"]["deepfake_v1"],
                        face_inner_res["raw_pos_probs"]["deepfake_v1"],
                        face_res["raw_pos_probs"]["deepfake_v1"],
                    ),
                    2,
                ),
                "ai_vs_df_vs_real": global_res["raw_pos_probs"]["vit_combined"],
                "raiw_source": raiw_prob,
                "raiw_status": raiw_status,
                "exif_status": exif_status,
            },
            "boundary_ela_ratio": ela_metrics["boundary_ela_ratio"],
            "fft_high_low_ratio": fft_high_low,
            "model_agreement_count": model_agree_total,
            "ela_stats": ela_metrics,
            "perimeter_forensics": perimeter_forensics,
            "oem_camera_exif": oem_exif_info,
            "real_camera_guard": real_camera_consistency_guard,
            "face_inner_raw": face_inner_res,
            "face_raw": face_res,
            "global_raw": global_res,
            "raiw_raw": raiw_res,
            "background_regions": bg_results,
        }

        backend_env = _resolve_backend_env()
        technical_details = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "full_image_ai": full_image_ai,
            "deepfake_siglip": deepfake_siglip,
            "ai_vs_df_synthetic": ai_vs_df_synthetic,
            "raiw_score": raiw_prob,
            "raiw_status": raiw_status,
            "face_ai": face_ai,
            "border_ai": border_ai,
            "exif_status": exif_status,
            "face_box_px": regions.get("face_box_px"),
            "face_area_ratio": face_area_ratio,
            "face_min_px": face_min_px,
            "face_weight": face_weight,
            "ignored_low_texture_strips": ignored_low_texture_strips,
            "border_ela_delta": border_ela_delta,
        }

        result_payload = {
            "verdict": verdict,
            "synthetic_probability": synthetic_probability,
            "manipulation_type": manipulation_type,
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "technical_details": technical_details,
            "signal_breakdown": {
                **signal_breakdown,
                "logic_version": DETECTOR_LOGIC_VERSION,
                "backend_env": backend_env,
                "technical_details": technical_details,
            },
            "forensic_summary": forensic_summary,
            "simple_checks": simple_checks,
        }

        if cache_key is not None:
            with self._cache_lock:
                self._result_cache[cache_key] = copy.deepcopy(result_payload)
                self._result_cache.move_to_end(cache_key)
                if len(self._result_cache) > MAX_CACHE_ENTRIES:
                    self._result_cache.popitem(last=False)

        return result_payload
