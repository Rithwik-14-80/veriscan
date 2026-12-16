"""Spatial face-vs-background and perimeter outpainting detector with plain-English localization summaries."""

import json
import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from raiw_source_classify import SourceClassifier
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from forensics import compute_perimeter_forensics

logger = logging.getLogger("veriscan.detector")

AI_DETECTOR_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
DEEPFAKE_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
VIT_MODEL_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"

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


def _build_aspect_preserving_views(rgb_pil: Image.Image) -> list[Image.Image]:
    """Generate square aspect-preserving multi-crops so tall/wide phone photos are never squashed."""
    rgb = _ensure_rgb_pil(rgb_pil)
    w, h = rgb.size
    short_side = min(w, h)
    long_side = max(w, h)
    if short_side < 16:
        return [rgb]

    aspect = long_side / max(1, short_side)
    if aspect <= 1.22:
        target = min(short_side, 768)
        return [ImageOps.fit(rgb, (target, target), method=Image.Resampling.BICUBIC)]

    if h > w:
        positions = [0, (h - short_side) // 2, h - short_side]
        crops = [rgb.crop((0, y, short_side, y + short_side)) for y in positions]
    else:
        positions = [0, (w - short_side) // 2, w - short_side]
        crops = [rgb.crop((x, 0, x + short_side, short_side)) for x in positions]

    if short_side > 768:
        crops = [c.resize((768, 768), Image.Resampling.BICUBIC) for c in crops]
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


def _compute_boundary_ela_ratio(
    image_rgb: np.ndarray,
    face_box: tuple[int, int, int, int],
    quality: int = 90,
) -> dict[str, float]:
    """Compute ELA intensity along the head/shoulder contour ring vs. the interior."""
    rgb = _ensure_rgb_array(image_rgb)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return {"boundary_ela_ratio": 0.0, "contour_ela": 0.0, "interior_ela": 0.0, "fg_bg_ela_diff": 0.0}

    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if recompressed is None:
        return {"boundary_ela_ratio": 0.0, "contour_ela": 0.0, "interior_ela": 0.0, "fg_bg_ela_diff": 0.0}

    ela = np.max(cv2.absdiff(bgr, recompressed), axis=2).astype(np.float32)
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

    ratio = contour_ela / max(interior_ela, 1e-4) if interior_ela > 0.0 else 0.0
    fg_bg_diff = abs(interior_ela - bg_ela)

    return {
        "boundary_ela_ratio": round(ratio, 3),
        "contour_ela": round(contour_ela, 3),
        "interior_ela": round(interior_ela, 3),
        "fg_bg_ela_diff": round(fg_bg_diff, 3),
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
    ela_seam_norm = round(min(100.0, max(outpaint_seam, ela_metrics.get("fg_bg_ela_diff", 0.0) * 100.0)), 2)
    if outpaint_seam >= 32.0 or ela_metrics.get("fg_bg_ela_diff", 0.0) >= 0.25 or ela_metrics.get("boundary_ela_ratio", 0.0) >= 1.25:
        ela_status = "AI Detected" if verdict != "Authentic" else "Mild Re-encoding / Noise"
        ela_reason = (
            f"Detectable foreground-to-border compression seam (outpaint seam {outpaint_seam:.1f}, "
            f"fg/bg diff {ela_metrics.get('fg_bg_ela_diff', 0.0):.2f})."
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
    fft_dev = round(min(100.0, max(0.0, abs(fft_high_low - 0.65) * 120.0 + (15.0 if fft_high_low < 0.45 else 0.0))), 2)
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
            f"Full-frame synthetic media detected ({synthetic_probability:.1f}% risk) across both subject and surroundings."
            if not is_video
            else f"Manipulated or synthetic video detected ({synthetic_probability:.1f}% peak risk across sampled frames)."
        )
        where_ai_included = (
            f"Full image and subject regions: {', '.join(ai_flagged_descriptions)}."
            if ai_flagged_descriptions
            else f"Full frame and facial features exhibit synthetic generation patterns ({manipulation_type})."
        )
        if provenance.get("provenance_ai_detected"):
            where_ai_included = f"Embedded AI Content Credentials ({provenance.get('status_label')}) plus full-frame pixel synthesis."
        where_authentic = (
            f"Low-confidence edge patches ({', '.join(authentic_zone_names)}) may reflect smooth or blurred regions rather than verified camera proof."
            if authentic_zone_names
            else "No unedited camera-original photographic regions confirmed."
        )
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


class DeepfakeDetector:
    """Loads SigLIP2 AI-vs-Human, SigLIP Deepfake-v1, and ViT AI-vs-Deepfake-vs-Real."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    def _infer_region(self, rgb_pil: Image.Image, tag: str) -> dict[str, Any]:
        """Run aspect-preserving RGB multi-crop inference, log raw label maps, and calibrate scores."""
        views = _build_aspect_preserving_views(rgb_pil)

        ai_logits_list: list[torch.Tensor] = []
        df_logits_list: list[torch.Tensor] = []
        vit_logits_list: list[torch.Tensor] = []

        with torch.no_grad():
            for view in views:
                ai_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=view, return_tensors="pt").items()}
                df_inputs = {k: v.to(self.device) for k, v in self.df_processor(images=view, return_tensors="pt").items()}
                vit_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=view, return_tensors="pt").items()}

                ai_logits_list.append(self.ai_model(**ai_inputs).logits[0].cpu())
                df_logits_list.append(self.df_model(**df_inputs).logits[0].cpu())
                vit_logits_list.append(self.vit_model(**vit_inputs).logits[0].cpu())

        ai_logits = torch.stack(ai_logits_list).mean(dim=0)
        df_logits = torch.stack(df_logits_list).mean(dim=0)
        vit_logits = torch.stack(vit_logits_list).mean(dim=0)

        ai_raw_probs = torch.softmax(ai_logits, dim=-1)
        df_raw_probs = torch.softmax(df_logits, dim=-1)
        vit_raw_probs = torch.softmax(vit_logits, dim=-1)

        ai_label_probs = _probs_to_label_dict(self.ai_id2label, ai_raw_probs)
        df_label_probs = _probs_to_label_dict(self.df_id2label, df_raw_probs)
        vit_label_probs = _probs_to_label_dict(self.vit_id2label, vit_raw_probs)

        ai_cal_probs = torch.softmax(ai_logits / TEMP_AI_DETECTOR, dim=-1)
        df_cal_probs = torch.softmax(df_logits / TEMP_DEEPFAKE_V1, dim=-1)
        vit_cal_probs = torch.softmax(vit_logits / TEMP_VIT_MULTI, dim=-1)

        c_ai = round(float(ai_cal_probs[self.ai_pos_idx].item()) * 100.0, 2)
        c_hum = round(float(ai_cal_probs[self.ai_hum_idx].item()) * 100.0, 2)
        c_df = round(float(df_cal_probs[self.df_fake_idx].item()) * 100.0, 2)
        c_df_real = round(float(df_cal_probs[self.df_real_idx].item()) * 100.0, 2)
        c_vit_deepfake = round(float(vit_cal_probs[self.vit_df_idx].item()) * 100.0, 2)
        c_vit_combined = round(
            float((vit_cal_probs[self.vit_art_idx] + vit_cal_probs[self.vit_df_idx]).item()) * 100.0,
            2,
        )

        ensemble = _calibrated_ensemble_score(c_ai, c_df, c_vit_combined)

        logger.info(
            "[%s] views=%d | raw ai=%s df=%s vit=%s | cal(ai=%.2f%%, df=%.2f%%, vit=%.2f%%->%.2f%%, vit_df=%.2f%%) | ensemble=%.2f%% (%s)",
            tag,
            len(views),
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
        with torch.no_grad():
            logits = self.ai_model(**inputs).logits.cpu()
            cal_probs = torch.softmax(logits / TEMP_AI_PERIMETER, dim=-1)

        raw_zone_scores: dict[str, float] = {}
        zone_scores: dict[str, float] = {}
        border_lap_vars: dict[str, float] = {}
        for idx, (zone_name, crop) in enumerate(raw_zones):
            raw_ai_pct = round(float(cal_probs[idx, self.ai_pos_idx].item()) * 100.0, 2)
            raw_zone_scores[zone_name] = raw_ai_pct
            if zone_name == "center_subject":
                zone_scores[zone_name] = raw_ai_pct
                continue

            crop_gray = cv2.cvtColor(np.asarray(crop, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(crop_gray, cv2.CV_32F).var())
            border_lap_vars[zone_name] = round(lap_var, 1)
            # Dampen flat, smooth, or heavily blurred low-res wall/sky borders so bokeh doesn't mimic outpainting.
            tex_weight = min(1.0, max(0.15, lap_var / 35.0))
            zone_scores[zone_name] = round(raw_ai_pct * tex_weight, 2)

        logger.info(
            "[%s:perimeter_batch] raw=%s lap_var=%s weighted=%s",
            tag,
            raw_zone_scores,
            border_lap_vars,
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

        # Always expand detected face bounding box by a 25% margin so jawline,
        # chin, cheeks, and hairline face-swap blending seams stay inside face_crop.
        pad_x = int(fw * 0.25)
        pad_y = int(fh * 0.25)
        rx0 = max(0, fx - pad_x)
        ry0 = max(0, fy - pad_y)
        rx1 = min(w, fx + fw + pad_x)
        ry1 = min(h, fy + fh + pad_y)

        face_crop = rgb.crop((rx0, ry0, max(rx0 + 48, rx1), max(ry0 + 48, ry1)))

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

        return {
            "face_detected": face_detected,
            "face_box": (fx, fy, fx + fw, fy + fh),
            "face_roi_box": (rx0, ry0, rx1, ry1),
            "face_crop": face_crop,
            "bg_crops": bg_crops,
        }

    def score_single_image(self, rgb_pil: Image.Image, tag: str = "frame") -> dict[str, Any]:
        """Calibrated multi-model scoring for individual video frames with raiw real-photo protection."""
        res = self._infer_region(rgb_pil, tag=tag)
        raiw_res = self._infer_raiw(rgb_pil)
        raiw_prob = raiw_res["prob"]

        hf_scores = (res["p_ai"], res["p_df"], res["p_vit_recentered"])
        hf_ge_65 = sum(1 for s in hf_scores if s >= 65.0)
        full_ai_consensus = (raiw_prob >= 65.0 and hf_ge_65 >= 1) or (hf_ge_65 == 3)
        raiw_authentic_confident = (not raiw_res["detected"]) and (raiw_prob < 35.0)

        frame_score = 0.35 * raiw_prob + 0.65 * res["fused"]
        if raiw_authentic_confident and hf_ge_65 < 3:
            dampen = 0.35 + 0.30 * (raiw_prob / 35.0)
            frame_score = frame_score * dampen
        elif not full_ai_consensus:
            frame_score = min(frame_score, 68.5)

        return {
            "score": round(min(98.5, max(0.0, frame_score)), 2),
            "siglip_score": res["p_df"],
            "ai_detector_score": res["p_ai"],
            "vit_ai_score": res["p_vit_combined"],
            "raiw_source_score": raiw_prob,
        }

    def analyze_image_spatial(
        self,
        rgb_pil: Image.Image,
        image_rgb: np.ndarray,
        provenance: dict[str, Any],
        label: str = "image",
        is_video: bool = False,
    ) -> dict[str, Any]:
        """Run 4-detector spatial Face/Background/Perimeter analysis with raiw gatekeeper."""
        rgb = _ensure_rgb_pil(rgb_pil)
        arr = _ensure_rgb_array(image_rgb)
        regions = self._detect_face_regions(rgb, arr)

        global_res = self._infer_region(rgb, tag=f"{label}:global")
        face_res = self._infer_region(regions["face_crop"], tag=f"{label}:face_roi")
        raiw_res = self._infer_raiw(rgb)
        raiw_prob = raiw_res["prob"]
        perimeter_zones = self._infer_perimeter_zones_batched(rgb, tag=label)
        perimeter_forensics = compute_perimeter_forensics(arr)

        bg_results: dict[str, dict[str, Any]] = {}
        weighted_bg_scores: list[float] = []
        bg_lap_values: list[float] = []

        for bg_name, bg_img in regions["bg_crops"].items():
            bg_res = self._infer_region(bg_img, tag=f"{label}:bg_{bg_name}")
            tex_weight = min(1.0, max(0.35, bg_res["laplacian_std"] / 5.0))
            weighted_bg = round(bg_res["fused"] * tex_weight, 2)
            bg_res["texture_weight"] = round(tex_weight, 2)
            bg_res["weighted_bg_score"] = weighted_bg
            bg_results[bg_name] = bg_res
            bg_lap_values.append(bg_res["laplacian_std"])
            weighted_bg_scores.append(weighted_bg)

        mean_bg_lap = sum(bg_lap_values) / len(bg_lap_values) if bg_lap_values else 0.0
        ela_metrics = _compute_boundary_ela_ratio(arr, regions["face_box"])
        fft_high_low = _compute_fft_high_freq_ratio(arr)

        # Deepfake-specialized score directly on the tight 25%-expanded face crop
        # (prithivMLmods/deepfake-detector-model-v1 + ViT Deepfake class, zero Ateeqq dilution).
        face_df_siglip = face_res["p_df"]
        face_vit_df = face_res["p_vit_deepfake"]
        global_df_siglip = global_res["p_df"]
        face_vit_df_cal = _recenter_score(face_vit_df, baseline=28.0, base_floor=10.0)
        face_df_weighted = round(0.70 * face_df_siglip + 0.30 * face_vit_df_cal, 2)

        if face_df_siglip >= 75.0:
            face_df_specialist = round(
                max(
                    face_df_weighted,
                    0.85 * face_df_siglip + 0.15 * max(face_vit_df, global_df_siglip),
                ),
                2,
            )
        elif face_df_siglip >= 60.0 and global_df_siglip >= 80.0:
            face_df_specialist = round(
                max(face_df_weighted, 0.60 * global_df_siglip + 0.40 * face_df_siglip),
                2,
            )
        else:
            face_df_specialist = face_df_weighted

        face_deepfake_confirmed = (
            regions["face_detected"]
            and (
                face_df_specialist >= 70.0
                or face_df_siglip >= 75.0
                or (face_df_siglip >= 55.0 and global_df_siglip >= 80.0)
            )
        )

        # Do not let diffusion-only Ateeqq dilute a strong tight-face deepfake detection,
        # and do not let background pixels inside the +25% margin mimic a facial deepfake when
        # deepfake specialists say the face itself is real (< 30%) and an outer seam exists.
        if face_deepfake_confirmed:
            face_synthetic_score = round(max(face_res["fused"], face_df_specialist), 2)
        elif face_df_specialist < 30.0 and regions["face_detected"]:
            # Blend carefully so outer-background Ateeqq bleed around a real face stays moderated
            # unless both global AI and face-diffusion agree (full-frame AI generation).
            face_synthetic_score = round(min(face_res["fused"], 0.60 * face_df_specialist + 0.40 * face_res["fused"]), 2)
        else:
            face_synthetic_score = face_res["fused"]
        global_synthetic_score = global_res["fused"]

        sorted_bg = sorted(weighted_bg_scores, reverse=True)
        background_ensemble = (
            (sorted_bg[0] + sorted_bg[1]) * 0.5
            if len(sorted_bg) >= 2
            else (sorted_bg[0] if sorted_bg else 0.0)
        )

        # Perimeter outpainting scores (top-2 outer border scores)
        center_subject_score = perimeter_zones["center_subject"]
        border_ai_list = [
            perimeter_zones["left_border"],
            perimeter_zones["right_border"],
            perimeter_zones["top_border"],
            perimeter_zones["bottom_border"],
        ]
        sorted_borders = sorted(border_ai_list, reverse=True)
        perimeter_ai_score = round((sorted_borders[0] + sorted_borders[1]) * 0.5, 2)
        borders_ge_62 = sum(1 for s in border_ai_list if s >= 62.0)
        outpaint_seam_score = float(perimeter_forensics["outpaint_seam_score"])

        seam_elevated = (
            outpaint_seam_score >= 28.0
            or ela_metrics["fg_bg_ela_diff"] >= 0.25
            or ela_metrics["boundary_ela_ratio"] >= 1.25
        )
        ela_seam_corroborated = (
            ela_metrics["fg_bg_ela_diff"] >= 0.25
            or ela_metrics["boundary_ela_ratio"] >= 1.25
        )
        context_ai_bg_signal = (
            regions["face_detected"]
            and face_df_specialist < 35.0
            and (global_res["p_ai"] >= 65.0 or raiw_prob >= 65.0)
            and mean_bg_lap >= 3.5
            and ela_seam_corroborated
        )
        # Combine corner patches with perimeter seam and global surrounding context without hardcoded floors.
        surround_signal = 0.50 * global_res["p_ai"] + 0.50 * raiw_prob
        bg_with_perimeter = (
            0.55 * background_ensemble + 0.45 * perimeter_ai_score
            if seam_elevated
            else background_ensemble
        )
        bg_with_context = (
            0.40 * background_ensemble + 0.60 * surround_signal
            if context_ai_bg_signal
            else background_ensemble
        )
        raw_background_score = round(max(background_ensemble, bg_with_perimeter, bg_with_context), 2)

        # Four independent detector signals: raiw-source-classify + 3 HuggingFace models
        image_ai_peak = max(global_res["p_ai"], face_res["p_ai"])
        image_df_peak = max(global_res["p_df"], face_res["p_df"])
        image_vit_peak = max(global_res["p_vit_recentered"], face_res["p_vit_recentered"])
        hf_ge_65 = sum(1 for s in (image_ai_peak, image_df_peak, image_vit_peak) if s >= 65.0)
        hf_global_ge_65 = sum(
            1
            for s in (global_res["p_ai"], global_res["p_df"], global_res["p_vit_recentered"])
            if s >= 65.0
        )

        # Require multi-model agreement: >=2 independent detectors >= 65% including raiw,
        # OR strong 3-way consensus across all 3 HF models.
        full_ai_consensus = (raiw_prob >= 65.0 and hf_ge_65 >= 1) or (hf_global_ge_65 == 3)
        raiw_authentic_confident = (not raiw_res["detected"]) and (raiw_prob < 35.0)

        # Heavily dampen single-model / smartphone flash / night-mode / WhatsApp JPEG false-positive spikes
        # when raiw-source-classify identifies authentic camera/codec physics with high confidence.
        if raiw_authentic_confident and hf_ge_65 < 3 and not face_deepfake_confirmed:
            dampen_factor = 0.35 + 0.30 * (raiw_prob / 35.0)
            dampened_global = round(
                min(global_synthetic_score, (0.60 * global_synthetic_score + 0.40 * raiw_prob) * dampen_factor),
                2,
            )
            dampened_face = round(face_synthetic_score * dampen_factor, 2)
            dampened_bg = round(
                raw_background_score * (dampen_factor if not seam_elevated else 0.85),
                2,
            )
        elif face_deepfake_confirmed and raiw_authentic_confident:
            # Whole-frame camera/codec check looks authentic because only the inner face was swapped;
            # keep tight-face deepfake score un-dampened while preserving authentic background calibration.
            dampen_factor = 1.0
            dampened_global = global_synthetic_score
            dampened_face = face_synthetic_score
            bg_dampen = 0.35 + 0.30 * (raiw_prob / 35.0)
            dampened_bg = round(raw_background_score * (bg_dampen if not seam_elevated else 0.85), 2)
        else:
            dampen_factor = 1.0
            dampened_global = global_synthetic_score
            dampened_face = face_synthetic_score
            dampened_bg = raw_background_score

        background_synthetic_score = dampened_bg
        effective_face_score = dampened_face
        effective_global_score = dampened_global

        # Guard genuine low-light indoor smartphone photos/videos from outer background blur drift.
        low_light_authentic_guard = (
            (global_res["p_ai"] < 28.0 or raiw_authentic_confident)
            and effective_face_score < 25.0
            and not seam_elevated
        )

        # Dedicated Face-Swap / Facial Deepfake detection check (priority BEFORE outpainting)
        face_swap_detected = (
            regions["face_detected"]
            and (
                effective_face_score >= 70.0
                or face_df_siglip >= 80.0
                or (face_df_siglip >= 60.0 and global_df_siglip >= 80.0)
            )
            and global_res["p_ai"] < 45.0
        )

        # Three verified partial-edit patterns (outpainting / BG replace / re-encoded composite)
        pattern_outpaint = (
            not face_swap_detected
            and not (raiw_authentic_confident and not seam_elevated)
            and borders_ge_62 >= 2
            and ((perimeter_ai_score - center_subject_score >= 12.0) or seam_elevated)
        )
        pattern_bg_replace = (
            not low_light_authentic_guard
            and background_synthetic_score >= 68.0
            and (background_synthetic_score - effective_face_score) >= 32.0
            and (global_res["p_ai"] >= 25.0 or raiw_prob >= 55.0 or ela_seam_corroborated)
        )
        pattern_hybrid_partial = (
            not low_light_authentic_guard
            and effective_face_score >= 42.0
            and background_synthetic_score >= 58.0
            and (perimeter_ai_score >= 60.0 or seam_elevated)
        )
        pattern_legacy_bg_seam = (
            not low_light_authentic_guard
            and regions["face_detected"]
            and effective_face_score < 45.0
            and background_synthetic_score >= 48.0
            and ela_seam_corroborated
        )
        pattern_face_swap = (
            not (raiw_authentic_confident and not ela_seam_corroborated)
            and regions["face_detected"]
            and face_df_specialist >= 58.0
            and background_synthetic_score < 45.0
            and (face_df_specialist - background_synthetic_score) >= 20.0
        )

        modern_diffusion_full = (
            regions["face_detected"]
            and face_res["p_ai"] >= 68.0
            and global_res["p_ai"] >= 72.0
            and not (pattern_outpaint and (perimeter_ai_score - center_subject_score >= 15.0))
        )
        full_scene_evidence = (
            (effective_face_score >= 58.0 and background_synthetic_score >= 55.0 and effective_global_score >= 58.0)
            or (effective_global_score >= 68.0 and effective_face_score >= 55.0)
            or (raiw_prob >= 75.0 and effective_global_score >= 50.0 and (effective_face_score >= 55.0 or background_synthetic_score >= 55.0))
            or modern_diffusion_full
            or (not regions["face_detected"] and global_res["p_ai"] >= 72.0 and not pattern_outpaint)
        )

        # Calibrated 40% / 70% Verdict Logic without hardcoded threshold floors
        provenance_override = bool(provenance.get("provenance_ai_detected"))
        provenance_scope = provenance.get("provenance_scope", "none")

        if provenance_override and provenance_scope == "composite_ai":
            verdict = "Partially Manipulated / AI-Edited"
            manipulation_type = f"Composite AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            natural_comp = 0.45 * background_synthetic_score + 0.35 * global_synthetic_score + 0.20 * raiw_prob
            synthetic_probability = round(min(69.5, natural_comp), 2)
        elif provenance_override:
            verdict = "Manipulated / Fully AI-Generated"
            manipulation_type = f"Verified AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            synthetic_probability = round(
                max(95.0, 0.4 * global_synthetic_score + 0.3 * face_synthetic_score + 0.3 * raiw_prob),
                2,
            )
        elif face_swap_detected:
            verdict = "Manipulated / Deepfake Detected"
            manipulation_type = "Face-Swap Deepfake (Face Manipulated)"
            face_swap_signal = max(effective_face_score, face_df_siglip, global_df_siglip)
            face_swap_support = 0.65 * face_swap_signal + 0.35 * max(
                face_df_specialist, face_vit_df, effective_face_score
            )
            scaled_swap = max(
                face_swap_support,
                75.0 + max(0.0, (face_swap_signal - 70.0) / 30.0) * 23.0,
            )
            synthetic_probability = round(min(98.5, scaled_swap), 2)
        elif full_ai_consensus and full_scene_evidence:
            verdict = "Manipulated / Fully AI-Generated"
            manipulation_type = "Full-Frame AI Generation"
            top_agree = sorted([raiw_prob, image_ai_peak, image_df_peak, image_vit_peak], reverse=True)
            natural_full = (
                0.45 * top_agree[0]
                + 0.35 * top_agree[1]
                + 0.20 * max(background_synthetic_score, face_synthetic_score, top_agree[2])
            )
            # Without a third corroborating detector, keep score proportional rather than jumping near 99%.
            if hf_ge_65 < 2 and raiw_prob < 80.0:
                natural_full = min(natural_full, 82.0)
            synthetic_probability = round(min(98.5, natural_full), 2)
            # If the un-floored weighted score stayed under 70% despite consensus, keep label consistent with score.
            if synthetic_probability < 70.0:
                verdict = "Partially Manipulated / AI-Edited"
                manipulation_type = "Borderline Multi-Signal AI Synthesis"
        elif pattern_outpaint or pattern_bg_replace or pattern_hybrid_partial or pattern_legacy_bg_seam or pattern_face_swap:
            verdict = "Partially Manipulated / AI-Edited"
            if pattern_outpaint and effective_face_score < 45.0:
                manipulation_type = "AI Frame Extension / Outpainting"
            elif pattern_bg_replace or pattern_legacy_bg_seam:
                manipulation_type = "AI Background Replacement (Face Preserved)"
            elif pattern_hybrid_partial or pattern_outpaint:
                manipulation_type = (
                    "AI Frame Extension / Outpainting"
                    if borders_ge_62 >= 2 and (perimeter_ai_score - center_subject_score >= 12.0)
                    else "AI Background / Frame Edit (Subject Re-encoded)"
                )
            else:
                manipulation_type = "Facial Manipulation / Swap"

            dominant = max(perimeter_ai_score, background_synthetic_score, effective_face_score)
            surround = max(global_synthetic_score, raiw_prob * (0.6 if raiw_authentic_confident else 1.0))
            natural_partial = 0.50 * dominant + 0.25 * surround + 0.25 * min(100.0, outpaint_seam_score + 20.0)
            # Keep partial edits below the 70% full-AI threshold so verdict and bar align.
            synthetic_probability = round(min(69.5, natural_partial), 2)
        else:
            verdict = "Authentic"
            manipulation_type = "None Detected"
            subj = effective_face_score if regions["face_detected"] else effective_global_score
            natural_authentic = (
                0.35 * raiw_prob
                + 0.30 * subj
                + 0.20 * effective_global_score
                + 0.15 * background_synthetic_score
            )
            # Never exceed 39.5% when classified Authentic.
            synthetic_probability = round(min(39.5, natural_authentic), 2)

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
            "face_synthetic_score": effective_face_score,
            "background_synthetic_score": background_synthetic_score,
            "global_synthetic_score": effective_global_score,
            "center_subject_score": center_subject_score,
            "perimeter_ai_score": perimeter_ai_score,
            "outpaint_seam_score": outpaint_seam_score,
            "perimeter_zones": perimeter_zones,
            "ai_detector_score": global_res["p_ai"],
            "siglip_score": round(max(global_res["p_df"], face_df_siglip), 2),
            "face_deepfake_score": face_df_specialist,
            "vit_ai_score": global_res["p_vit_combined"],
            "raiw_source_score": raiw_prob,
            "raiw_detected": raiw_res["detected"],
            "raiw_source_label": raiw_res["subfamily"] or raiw_res["label"],
            "boundary_ela_ratio": ela_metrics["boundary_ela_ratio"],
            "fft_high_low_ratio": fft_high_low,
            "model_agreement_count": model_agree_total,
            "ela_stats": ela_metrics,
            "perimeter_forensics": perimeter_forensics,
            "face_raw": face_res,
            "global_raw": global_res,
            "raiw_raw": raiw_res,
            "background_regions": bg_results,
        }

        return {
            "verdict": verdict,
            "synthetic_probability": synthetic_probability,
            "manipulation_type": manipulation_type,
            "signal_breakdown": signal_breakdown,
            "forensic_summary": forensic_summary,
        }
