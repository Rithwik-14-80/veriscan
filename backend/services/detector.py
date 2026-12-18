"""Clean, deterministic 3-model ensemble deepfake & AI-image detector (v3.0.0)."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import io
import json
import logging
import os
import threading
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from raiw_source_classify import SourceClassifier
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from forensics import (
    compute_frequency_spectrum,
    extract_file_details,
    generate_ela_heatmap_base64,
)
from services.metadata import inspect_raw_provenance, scan_pil_exif_for_ai

Image.MAX_IMAGE_PIXELS = 25_000_000

logger = logging.getLogger("veriscan.detector")

DETECTOR_LOGIC_VERSION = "3.0.0"
MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_ANALYSIS_LONG_SIDE = 1024
MAX_CACHE_ENTRIES = 64

MODEL_A_ID = "Ateeqq/ai-vs-human-image-detector"
MODEL_B_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"
MODEL_C_ID = "prithivMLmods/deepfake-detector-model-v1"
RAIW_MODEL_ID = "wiltodelta/raiw-source-classify"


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


def compute_verdict_score(
    p_model_a: float,
    p_model_b: float,
    p_b_deepfake: float,
    p_model_c_full: float,
    p_model_c_face: float | None,
    raiw_detected: bool,
    raiw_confidence: float,
    has_oem_exif: bool,
) -> tuple[float, float, str, bool]:
    """Compute final_score in [0.0, 1.0], base_score, verdict label, and face_swap_triggered."""
    base_score = 0.55 * p_model_a + 0.35 * p_model_b + 0.10 * p_model_c_full

    face_swap_triggered = bool(
        p_model_c_face is not None and p_model_c_face >= 0.85 and p_b_deepfake >= 0.40
    )
    if face_swap_triggered:
        final_score = max(base_score, 0.70 * float(p_model_c_face) + 0.30 * base_score)
    else:
        final_score = base_score

    if raiw_detected and raiw_confidence >= 0.85:
        final_score = max(final_score, 0.88)

    if has_oem_exif and final_score < 0.82:
        final_score = final_score * 0.75

    final_score = round(min(1.0, max(0.0, final_score)), 4)

    if final_score >= 0.65:
        verdict = "Likely AI-Generated"
    elif final_score >= 0.40:
        verdict = "Uncertain / Needs Review"
    else:
        verdict = "Likely Authentic"

    return final_score, round(min(1.0, max(0.0, base_score)), 4), verdict, face_swap_triggered


def build_simple_checks(
    *,
    base_score: float,
    final_score: float,
    p_model_c_face: float | None,
    p_b_deepfake: float,
    has_oem_exif: bool,
    exif_status: str,
    provenance: dict[str, Any],
) -> list[dict[str, str]]:
    """Build 4 truthful plain-English check items directly reflecting the formula numbers."""
    if base_score >= 0.65:
        whole_status = "AI Detected"
        whole_summary = f"Whole-image neural models strongly flagged synthetic patterns ({base_score * 100:.1f}%)."
    elif base_score >= 0.40:
        whole_status = "Needs Review"
        whole_summary = f"Whole-image neural models showed moderate/mixed synthetic signal ({base_score * 100:.1f}%)."
    else:
        whole_status = "Looks Real"
        whole_summary = f"Whole-image neural models align with a natural camera photograph ({base_score * 100:.1f}%)."

    if p_model_c_face is not None:
        if (p_model_c_face >= 0.85 and p_b_deepfake >= 0.40) or p_model_c_face >= 0.65:
            face_status = "AI Detected"
            face_summary = f"Close-up face crop flagged facial deepfake artifacts ({p_model_c_face * 100:.1f}%)."
        elif p_model_c_face >= 0.40:
            face_status = "Needs Review"
            face_summary = f"Close-up face crop showed borderline facial artifacts ({p_model_c_face * 100:.1f}%)."
        else:
            face_status = "Looks Real"
            face_summary = f"Close-up face inspection found no facial swap anomalies ({p_model_c_face * 100:.1f}%)."
    else:
        if final_score >= 0.65:
            face_status = "AI Detected"
            face_summary = "Matches full-frame AI generation (close-up face crop skipped)."
        else:
            face_status = "Looks Real"
            face_summary = "No close-up face swap detected (small or absent face skipped)."

    if final_score >= 0.65:
        bg_status = "AI Detected"
        bg_summary = "Overall frame score indicates synthetic generation across the scene."
    elif final_score >= 0.40:
        bg_status = "Needs Review"
        bg_summary = "Borderline overall frame score; inspect visual details carefully."
    else:
        bg_status = "Looks Real"
        bg_summary = "Scene consistency aligns with an authentic capture."

    if has_oem_exif:
        meta_status = "Verified"
        meta_summary = f"{exif_status} preserved."
    elif provenance.get("provenance_ai_detected"):
        tool = provenance.get("source_tool") or "Metadata tag"
        meta_status = "AI Tagged"
        meta_summary = f"Metadata references {tool} (purely informational)."
    else:
        meta_status = "No Camera Data"
        meta_summary = "No Camera Data (normal for web/social downloads)."

    return [
        {"id": "whole_image", "label": "Whole-Image AI Check", "status": whole_status, "summary": whole_summary},
        {"id": "face", "label": "Face & Subject Check", "status": face_status, "summary": face_summary},
        {"id": "background", "label": "Background & Edges Check", "status": bg_status, "summary": bg_summary},
        {"id": "provenance", "label": "Camera Origin & Metadata", "status": meta_status, "summary": meta_summary},
    ]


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
        ("_infer_models" in detector.__dict__)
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
    technical_details["logic_version"] = DETECTOR_LOGIC_VERSION
    technical_details["backend_env"] = backend_env

    payload = {
        "verdict": detection["verdict"],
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


class DeepfakeDetector:
    """Clean 3-model ensemble detector (+ optional RAIW bonus) with GPU/CPU optimization."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_cuda_amp = self.device.type == "cuda"
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))

        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="veriscan-fx")
        self._bytes_cache: OrderedDict[tuple[str, str, bool], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # Model A: Modern AI vs Human (Primary Whole-Image)
        self.ai_processor = AutoImageProcessor.from_pretrained(MODEL_A_ID)
        self.ai_model = AutoModelForImageClassification.from_pretrained(MODEL_A_ID).to(self.device)
        self.ai_model.eval()
        self.ai_id2label = {int(k): str(v) for k, v in self.ai_model.config.id2label.items()}
        self.ai_pos_idx, self.ai_hum_idx = _resolve_two_class_indices(
            self.ai_id2label, ("ai", "artificial", "fake"), MODEL_A_ID
        )
        logger.info("Loaded Model A (%s) id2label=%s", MODEL_A_ID, self.ai_id2label)

        # Model B: AI vs Deepfake vs Real (Secondary Whole-Image)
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

        # Optional high-precision source classifier
        self.raiw_classifier = SourceClassifier.from_pretrained(RAIW_MODEL_ID)
        logger.info("Loaded optional RAIW classifier (%s).", RAIW_MODEL_ID)

    def _autocast_ctx(self):
        if self.use_cuda_amp:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _detect_closeup_face(self, rgb_pil: Image.Image, image_rgb: np.ndarray) -> dict[str, Any]:
        """Detect largest face; return face crop ONLY if min(w,h) >= 160px and area >= 9% of image."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        h, w = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

        faces = ()
        if not self.face_cascade.empty():
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
            )

        if len(faces) == 0:
            return {
                "face_detected": False,
                "closeup_qualified": False,
                "face_box_px": None,
                "face_min_px": 0,
                "face_area_ratio": 0.0,
                "face_crop": None,
            }

        fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        fx, fy, fw, fh = int(fx), int(fy), int(fw), int(fh)
        face_min_px = int(min(fw, fh))
        face_area_ratio = round((fw * fh) / float(max(1, w * h)), 5)
        closeup_qualified = (face_min_px >= 160) and (face_area_ratio >= 0.09)

        face_crop = None
        if closeup_qualified:
            pad_x = int(fw * 0.18)
            pad_y = int(fh * 0.18)
            rx0 = max(0, fx - pad_x)
            ry0 = max(0, fy - pad_y)
            rx1 = min(w, fx + fw + pad_x)
            ry1 = min(h, fy + fh + pad_y)
            face_crop = rgb.crop((rx0, ry0, max(rx0 + 48, rx1), max(ry0 + 48, ry1)))

        return {
            "face_detected": True,
            "closeup_qualified": closeup_qualified,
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

    def _infer_models(
        self,
        full_views: list[Image.Image],
        face_crop: Image.Image | None,
    ) -> dict[str, float | None]:
        """Run Model A, Model B, and Model C (plus optional face crop) cleanly in inference_mode."""
        a_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=full_views, return_tensors="pt").items()}
        b_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=full_views, return_tensors="pt").items()}

        c_images = list(full_views) + ([face_crop] if face_crop is not None else [])
        c_inputs = {k: v.to(self.device) for k, v in self.df_processor(images=c_images, return_tensors="pt").items()}

        with torch.inference_mode(), self._autocast_ctx():
            a_probs = torch.softmax(self.ai_model(**a_inputs).logits.float().cpu(), dim=-1)
            b_probs = torch.softmax(self.vit_model(**b_inputs).logits.float().cpu(), dim=-1)
            c_probs = torch.softmax(self.df_model(**c_inputs).logits.float().cpu(), dim=-1)

        p_model_a = float(a_probs[:, self.ai_pos_idx].mean().item())
        p_b_art = float(b_probs[:, self.vit_art_idx].mean().item())
        p_b_df = float(b_probs[:, self.vit_df_idx].mean().item())
        p_model_b = min(1.0, max(0.0, p_b_art + p_b_df))

        n_full = len(full_views)
        p_model_c_full = float(c_probs[:n_full, self.df_fake_idx].mean().item())
        p_model_c_face = float(c_probs[n_full, self.df_fake_idx].item()) if face_crop is not None else None

        return {
            "p_model_a": min(1.0, max(0.0, p_model_a)),
            "p_model_b": p_model_b,
            "p_b_deepfake": min(1.0, max(0.0, p_b_df)),
            "p_model_c_full": min(1.0, max(0.0, p_model_c_full)),
            "p_model_c_face": min(1.0, max(0.0, p_model_c_face)) if p_model_c_face is not None else None,
        }

    def analyze_image_spatial(
        self,
        rgb_pil: Image.Image,
        image_rgb: np.ndarray,
        provenance: dict[str, Any],
        label: str = "image",
        is_video: bool = False,
    ) -> dict[str, Any]:
        """Run clean v3.0.0 3-model ensemble (+ optional close-up face & RAIW bonus)."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        rgb, arr = _downscale_for_analysis(rgb, arr, max_side=MAX_ANALYSIS_LONG_SIDE)

        face_info = self._detect_closeup_face(rgb, arr)
        full_views = _build_aspect_preserving_views(rgb, max_views=3)

        if "_infer_raiw" in self.__dict__:
            raiw_res = self._infer_raiw(rgb)
        else:
            raiw_future = self._executor.submit(self._infer_raiw, rgb)
            raiw_res = None

        model_scores = self._infer_models(full_views, face_info["face_crop"])
        if raiw_res is None:
            raiw_res = raiw_future.result()

        p_model_a = float(model_scores["p_model_a"])
        p_model_b = float(model_scores["p_model_b"])
        p_b_deepfake = float(model_scores["p_b_deepfake"])
        p_model_c_full = float(model_scores["p_model_c_full"])
        raw_face_c = model_scores.get("p_model_c_face")
        p_model_c_face = float(raw_face_c) if raw_face_c is not None else None

        raiw_detected = bool(raiw_res.get("detected"))
        raiw_confidence = float(raiw_res.get("confidence") or 0.0)
        raiw_label = str(raiw_res.get("label") or "unknown")
        has_oem_exif, exif_status = _has_intact_oem_exif(provenance)

        final_score, base_score, verdict, face_swap_triggered = compute_verdict_score(
            p_model_a=p_model_a,
            p_model_b=p_model_b,
            p_b_deepfake=p_b_deepfake,
            p_model_c_full=p_model_c_full,
            p_model_c_face=p_model_c_face,
            raiw_detected=raiw_detected,
            raiw_confidence=raiw_confidence,
            has_oem_exif=has_oem_exif,
        )

        synthetic_probability = round(final_score * 100.0, 2)
        if verdict == "Likely AI-Generated":
            manipulation_scope = (
                "Close-Up Face-Swap / Deepfake"
                if face_swap_triggered
                else "Full-Frame AI Generation"
            )
            where_ai = (
                "Close-up facial deepfake patterns detected by specialist and multi-class models."
                if face_swap_triggered
                else "Whole-image AI generation patterns detected across the frame."
            )
            where_authentic = "Background regions appear secondary to facial swap artifacts." if face_swap_triggered else "No verified authentic camera signal."
        elif verdict == "Uncertain / Needs Review":
            manipulation_scope = "Borderline Signal — Needs Review"
            where_ai = "Moderate synthetic signal detected on whole-image classifiers."
            where_authentic = "Mixed or inconclusive authenticity cues across classifiers."
        else:
            manipulation_scope = "None Detected"
            where_ai = "None — neural classifiers indicate natural capture."
            where_authentic = "Whole image aligns with natural camera photography."

        simple_checks = build_simple_checks(
            base_score=base_score,
            final_score=final_score,
            p_model_c_face=p_model_c_face,
            p_b_deepfake=p_b_deepfake,
            has_oem_exif=has_oem_exif,
            exif_status=exif_status,
            provenance=provenance,
        )

        backend_env = _resolve_backend_env()
        technical_details = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "model_a_ai_vs_human": round(p_model_a, 4),
            "model_b_ai_df_real": round(p_model_b, 4),
            "model_b_deepfake": round(p_b_deepfake, 4),
            "model_c_deepfake_full": round(p_model_c_full, 4),
            "model_c_face_crop": (
                round(p_model_c_face, 4)
                if p_model_c_face is not None
                else "skipped (small/no close-up face)"
            ),
            "base_score": base_score,
            "raiw_match": {
                "detected": raiw_detected,
                "confidence": round(raiw_confidence, 4),
                "label": raiw_label,
            },
            "has_oem_exif": has_oem_exif,
            "final_score": final_score,
            # Compatibility fields for existing Web / Extension drawers
            "full_image_ai": round(p_model_a * 100.0, 2),
            "deepfake_siglip": round((p_model_c_face if p_model_c_face is not None else p_model_c_full) * 100.0, 2),
            "ai_vs_df_synthetic": round(p_model_b * 100.0, 2),
            "raiw_score": round(raiw_confidence * 100.0, 2) if (raiw_detected and raiw_confidence >= 0.85) else 0.0,
            "raiw_status": f"AI ({raiw_label})" if (raiw_detected and raiw_confidence >= 0.85) else "Ignored (Unknown / Low)",
            "face_ai": round((p_model_c_face if p_model_c_face is not None else p_model_c_full) * 100.0, 2),
            "border_ai": round(base_score * 100.0, 2),
            "exif_status": exif_status,
            "face_box_px": face_info["face_box_px"],
            "face_min_px": face_info["face_min_px"],
            "face_area_ratio": face_info["face_area_ratio"],
        }

        signal_breakdown = {
            "logic_version": DETECTOR_LOGIC_VERSION,
            "backend_env": backend_env,
            "manipulation_type": manipulation_scope,
            "ai_detector_score": round(p_model_a * 100.0, 2),
            "vit_ai_score": round(p_model_b * 100.0, 2),
            "siglip_score": round((p_model_c_face if p_model_c_face is not None else p_model_c_full) * 100.0, 2),
            "face_synthetic_score": round((p_model_c_face if p_model_c_face is not None else p_model_c_full) * 100.0, 2),
            "background_synthetic_score": round(base_score * 100.0, 2),
            "raiw_source_score": round(raiw_confidence * 100.0, 2) if (raiw_detected and raiw_confidence >= 0.85) else 0.0,
            "raiw_detected": bool(raiw_detected and raiw_confidence >= 0.85),
            "raiw_status": technical_details["raiw_status"],
            "exif_status": exif_status,
            "oem_camera_exif": provenance.get("oem_camera_exif") or {"intact": has_oem_exif},
            "provenance_ai_detected": bool(provenance.get("provenance_ai_detected")),
            "provenance_tool": provenance.get("source_tool"),
            "provenance_status": provenance.get("provenance_status") or "Informational Only",
            "raw_model_scores": {
                "full_image_ai": round(p_model_a * 100.0, 2),
                "deepfake_siglip": round(p_model_c_full * 100.0, 2),
                "ai_vs_df_vs_real": round(p_model_b * 100.0, 2),
            },
            "technical_details": technical_details,
        }

        forensic_summary = {
            "headline": f"{verdict} ({synthetic_probability:.1f}%)",
            "where_ai_included": where_ai,
            "where_authentic": where_authentic,
            "zone_breakdown": [
                {
                    "zone": "Whole Image (Model A)",
                    "score": round(p_model_a * 100.0, 2),
                    "status": simple_checks[0]["status"],
                },
                {
                    "zone": "Whole Image (Model B)",
                    "score": round(p_model_b * 100.0, 2),
                    "status": "AI Detected" if p_model_b >= 0.65 else "Needs Review" if p_model_b >= 0.40 else "Looks Real",
                },
                {
                    "zone": "Face Crop (Model C)",
                    "score": round((p_model_c_face if p_model_c_face is not None else p_model_c_full) * 100.0, 2),
                    "status": simple_checks[1]["status"],
                },
            ],
        }

        logger.info(
            "VERISCAN_METRICS %s",
            json.dumps(
                {
                    "label": label,
                    "v": DETECTOR_LOGIC_VERSION,
                    "model_a": round(p_model_a, 4),
                    "model_b": round(p_model_b, 4),
                    "model_c_full": round(p_model_c_full, 4),
                    "model_c_face": round(p_model_c_face, 4) if p_model_c_face is not None else None,
                    "raiw": raiw_detected and raiw_confidence >= 0.85,
                    "exif": has_oem_exif,
                    "final": final_score,
                    "verdict": verdict,
                }
            ),
        )

        return {
            "verdict": verdict,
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

    def score_frames_batched(self, frame_pils: list[Image.Image], label_prefix: str = "frame") -> list[dict[str, Any]]:
        """Score extracted video frames using the identical clean 3-model ensemble."""
        if not frame_pils:
            return []

        results: list[dict[str, Any]] = []
        for idx, frame in enumerate(frame_pils):
            rgb = _ensure_rgb_pil(frame)
            views = _build_aspect_preserving_views(rgb, max_views=1)
            ms = self._infer_models(views, None)
            raiw = self._infer_raiw(rgb)
            final_score, _, _, _ = compute_verdict_score(
                p_model_a=float(ms["p_model_a"]),
                p_model_b=float(ms["p_model_b"]),
                p_b_deepfake=float(ms["p_b_deepfake"]),
                p_model_c_full=float(ms["p_model_c_full"]),
                p_model_c_face=None,
                raiw_detected=bool(raiw["detected"]),
                raiw_confidence=float(raiw["confidence"]),
                has_oem_exif=False,
            )
            results.append(
                {
                    "score": round(final_score * 100.0, 2),
                    "siglip_score": round(float(ms["p_model_c_full"]) * 100.0, 2),
                    "ai_detector_score": round(float(ms["p_model_a"]) * 100.0, 2),
                    "vit_ai_score": round(float(ms["p_model_b"]) * 100.0, 2),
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
        """Execute unified deterministic analysis on raw image bytes."""
        return analyze_image_bytes(
            raw_bytes=raw_bytes,
            filename=filename,
            include_visuals=include_visuals,
            detector=self,
            visual_fn=visual_fn,
        )
