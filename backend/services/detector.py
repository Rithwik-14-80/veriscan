"""Spatial face-vs-background multi-model AI and deepfake detector."""

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

logger = logging.getLogger("veriscan.detector")

AI_DETECTOR_MODEL_ID = "Ateeqq/ai-vs-human-image-detector"
DEEPFAKE_MODEL_ID = "prithivMLmods/deepfake-detector-model-v1"
VIT_MODEL_ID = "prithivMLmods/AI-vs-Deepfake-vs-Real"


def _resolve_two_class_indices(id2label: dict[Any, str], positive_tokens: tuple[str, ...], model_name: str) -> tuple[int, int]:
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


def _noisy_or_fuse(p_ai_pct: float, p_df_pct: float) -> float:
    """Peak-aware noisy-OR fusion preventing strong detections from being diluted."""
    p1 = max(0.0, min(1.0, p_ai_pct / 100.0))
    p2 = max(0.0, min(1.0, p_df_pct / 100.0))
    noisy_or = (1.0 - (1.0 - p1) * (1.0 - p2)) * 100.0
    return round(max(p_ai_pct, p_df_pct, noisy_or), 2)


def _laplacian_std(rgb_pil: Image.Image) -> float:
    """Measure local edge/texture richness to guard against blank-wall false positives."""
    gray = cv2.cvtColor(np.asarray(rgb_pil, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).std())


def _compute_boundary_ela_ratio(image_rgb: np.ndarray, face_box: tuple[int, int, int, int], quality: int = 90) -> dict[str, float]:
    """Compute ELA intensity along the head/shoulder contour ring vs. the interior."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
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

    # Approximate subject silhouette (face + upper shoulders) for contour ring analysis.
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

        # Model 3: Multi-class AI/Deepfake/Real ViT auxiliary model for background texture checks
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

    def _infer_region(self, rgb_pil: Image.Image, tag: str) -> dict[str, Any]:
        """Run all three models on a single image/crop and log raw logits and probabilities."""
        ai_inputs = {k: v.to(self.device) for k, v in self.ai_processor(images=rgb_pil, return_tensors="pt").items()}
        df_inputs = {k: v.to(self.device) for k, v in self.df_processor(images=rgb_pil, return_tensors="pt").items()}
        vit_inputs = {k: v.to(self.device) for k, v in self.vit_processor(images=rgb_pil, return_tensors="pt").items()}

        with torch.no_grad():
            ai_logits = self.ai_model(**ai_inputs).logits[0].cpu()
            ai_probs = torch.softmax(ai_logits, dim=-1)

            df_logits = self.df_model(**df_inputs).logits[0].cpu()
            df_probs = torch.softmax(df_logits, dim=-1)

            vit_logits = self.vit_model(**vit_inputs).logits[0].cpu()
            vit_probs = torch.softmax(vit_logits, dim=-1)

        p_ai = round(float(ai_probs[self.ai_pos_idx].item()) * 100.0, 2)
        p_hum = round(float(ai_probs[self.ai_hum_idx].item()) * 100.0, 2)

        p_df = round(float(df_probs[self.df_fake_idx].item()) * 100.0, 2)
        p_df_real = round(float(df_probs[self.df_real_idx].item()) * 100.0, 2)

        p_vit_art = round(float(vit_probs[self.vit_art_idx].item()) * 100.0, 2)
        p_vit_df = round(float(vit_probs[self.vit_df_idx].item()) * 100.0, 2)
        p_vit_combined = round(p_vit_art + p_vit_df, 2)

        logger.info(
            "[%s] ai-vs-human logits=%s {ai:%.2f%%, hum:%.2f%%} | deepfake-v1 logits=%s {Fake:%.2f%%, Real:%.2f%%} | vit_combined=%.2f%%",
            tag,
            [round(float(x), 4) for x in ai_logits.tolist()],
            p_ai,
            p_hum,
            [round(float(x), 4) for x in df_logits.tolist()],
            p_df,
            p_df_real,
            p_vit_combined,
        )

        return {
            "p_ai": p_ai,
            "p_hum": p_hum,
            "p_df": p_df,
            "p_df_real": p_df_real,
            "p_vit_combined": p_vit_combined,
            "fused": _noisy_or_fuse(p_ai, p_df),
            "laplacian_std": round(_laplacian_std(rgb_pil), 2),
        }

    def _detect_face_regions(self, rgb_pil: Image.Image, image_rgb: np.ndarray) -> dict[str, Any]:
        """Separate image into tight Face ROI and outer Background crops outside the face box."""
        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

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
            fw = int(w * 0.45)
            fh = int(h * 0.40)
            fx = (w - fw) // 2
            fy = int(h * 0.18)

        # For large close-up portraits, inset slightly (10%) so background edges don't leak into Face ROI.
        # For smaller distant faces (<35% image width), expand by 20% to retain sufficient facial context.
        if fw < int(w * 0.35):
            pad_x = int(fw * 0.25)
            pad_y = int(fh * 0.25)
            rx0 = max(0, fx - pad_x)
            ry0 = max(0, fy - pad_y)
            rx1 = min(w, fx + fw + pad_x)
            ry1 = min(h, fy + fh + pad_y)
        else:
            inset_x = int(fw * 0.10)
            inset_y = int(fh * 0.10)
            rx0 = max(0, fx + inset_x)
            ry0 = max(0, fy + inset_y)
            rx1 = min(w, fx + fw - inset_x)
            ry1 = min(h, fy + fh - inset_y)

        face_crop = rgb_pil.crop((rx0, ry0, max(rx0 + 32, rx1), max(ry0 + 32, ry1)))

        # Background crops outside the face bounding box (left/right strips + top/bottom corners).
        cw = max(48, int(w * 0.38))
        ch = max(48, int(h * 0.38))
        bg_crops: dict[str, Image.Image] = {
            "top_left": rgb_pil.crop((0, 0, cw, ch)),
            "top_right": rgb_pil.crop((w - cw, 0, w, ch)),
            "bottom_left": rgb_pil.crop((0, h - ch, cw, h)),
            "bottom_right": rgb_pil.crop((w - cw, h - ch, w, h)),
        }
        if fx > 48:
            bg_crops["left_strip"] = rgb_pil.crop((0, int(h * 0.15), fx, int(h * 0.80)))
        if w - (fx + fw) > 48:
            bg_crops["right_strip"] = rgb_pil.crop((fx + fw, int(h * 0.15), w, int(h * 0.80)))

        return {
            "face_detected": face_detected,
            "face_box": (fx, fy, fx + fw, fy + fh),
            "face_roi_box": (rx0, ry0, rx1, ry1),
            "face_crop": face_crop,
            "bg_crops": bg_crops,
        }

    def score_single_image(self, rgb_pil: Image.Image, tag: str = "frame") -> dict[str, Any]:
        """Dual-model noisy-OR scoring for individual video frames."""
        res = self._infer_region(rgb_pil, tag=tag)
        return {
            "score": res["fused"],
            "siglip_score": res["p_df"],
            "ai_detector_score": res["p_ai"],
            "vit_ai_score": res["p_vit_combined"],
        }

    def analyze_image_spatial(
        self,
        rgb_pil: Image.Image,
        image_rgb: np.ndarray,
        provenance: dict[str, Any],
        label: str = "image",
    ) -> dict[str, Any]:
        """Run Face ROI vs. Background vs. Full Frame spatial decomposition and 3-class verdict logic."""
        regions = self._detect_face_regions(rgb_pil, image_rgb)

        global_res = self._infer_region(rgb_pil, tag=f"{label}:global")
        face_res = self._infer_region(regions["face_crop"], tag=f"{label}:face_roi")

        bg_results: dict[str, dict[str, Any]] = {}
        reliable_bg_scores: list[float] = []
        bg_lap_values: list[float] = []

        for bg_name, bg_img in regions["bg_crops"].items():
            bg_res = self._infer_region(bg_img, tag=f"{label}:bg_{bg_name}")
            tex_weight = min(1.0, bg_res["laplacian_std"] / 4.0)
            # Combine all three detectors on each background region, weighted by texture richness.
            region_raw = max(bg_res["p_ai"], 0.5 * bg_res["p_df"] + 0.5 * bg_res["p_vit_combined"])
            weighted_bg = round(region_raw * tex_weight, 2)
            bg_res["texture_weight"] = round(tex_weight, 2)
            bg_res["weighted_bg_score"] = weighted_bg
            bg_results[bg_name] = bg_res
            bg_lap_values.append(bg_res["laplacian_std"])
            reliable_bg_scores.append(weighted_bg)

        mean_bg_lap = sum(bg_lap_values) / len(bg_lap_values) if bg_lap_values else 0.0
        ela_metrics = _compute_boundary_ela_ratio(image_rgb, regions["face_box"])

        face_synthetic_score = face_res["fused"]
        background_peak_score = max(reliable_bg_scores) if reliable_bg_scores else 0.0

        # When the isolated face is authentic (<35%) while the full frame + textured background
        # triggers the AI detector (>=85%) with elevated ELA contour/fg-bg contrast, that context delta
        # indicates AI background synthesis around a real subject.
        global_tex_weight = min(1.0, global_res["laplacian_std"] / 3.0)
        global_synthetic_score = round(
            _noisy_or_fuse(global_res["p_ai"] * global_tex_weight, global_res["p_df"]),
            2,
        )

        context_ai_bg_signal = (
            face_synthetic_score < 35.0
            and global_res["p_ai"] >= 85.0
            and mean_bg_lap >= 4.0
            and ela_metrics["fg_bg_ela_diff"] >= 0.15
        )
        background_synthetic_score = round(
            max(background_peak_score, 62.0 if context_ai_bg_signal else 0.0),
            2,
        )

        # 3-Class Spatial Verdict Logic
        provenance_override = bool(provenance.get("provenance_ai_detected"))
        provenance_scope = provenance.get("provenance_scope", "none")

        if provenance_override and provenance_scope == "composite_ai":
            verdict = "Partially Manipulated / AI-Edited"
            manipulation_type = f"Composite AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            synthetic_probability = round(max(60.0, background_synthetic_score, face_synthetic_score), 2)
        elif provenance_override:
            verdict = "Manipulated / Fully AI-Generated"
            manipulation_type = f"Verified AI Provenance ({provenance.get('source_tool') or 'C2PA'})"
            synthetic_probability = round(max(95.0, global_synthetic_score, face_synthetic_score), 2)
        elif (
            (face_synthetic_score >= 55.0 and background_synthetic_score >= 55.0)
            or (global_synthetic_score >= 70.0 and face_synthetic_score >= 50.0)
        ):
            verdict = "Manipulated / Fully AI-Generated"
            manipulation_type = "Full-Frame AI Generation"
            synthetic_probability = round(max(global_synthetic_score, face_synthetic_score, background_synthetic_score), 2)
        elif (
            (abs(face_synthetic_score - background_synthetic_score) >= 25.0 and (
                (face_synthetic_score >= 50.0 and background_synthetic_score < 45.0)
                or (background_synthetic_score >= 50.0 and face_synthetic_score < 45.0)
            ))
            or (face_synthetic_score < 45.0 and background_synthetic_score >= 50.0)
            or (face_synthetic_score >= 55.0 and background_synthetic_score < 40.0)
        ):
            verdict = "Partially Manipulated / AI-Edited"
            if face_synthetic_score < 45.0 and background_synthetic_score >= 50.0:
                manipulation_type = "AI Background Replacement (Face Preserved)"
            else:
                manipulation_type = "Facial Manipulation / Swap"
            synthetic_probability = round(max(background_synthetic_score, face_synthetic_score), 2)
        else:
            verdict = "Authentic"
            manipulation_type = "None Detected"
            synthetic_probability = round(
                max(face_synthetic_score, background_synthetic_score, 0.5 * global_synthetic_score),
                2,
            )

        logger.info(
            "[%s] SPATIAL SUMMARY | face=%.2f%% bg=%.2f%% global=%.2f%% ela_ratio=%.3f | %s (%s) -> %.2f%%",
            label,
            face_synthetic_score,
            background_synthetic_score,
            global_synthetic_score,
            ela_metrics["boundary_ela_ratio"],
            verdict,
            manipulation_type,
            synthetic_probability,
        )

        signal_breakdown = {
            "provenance_status": provenance.get("status_label", "No Manifest / Stripped"),
            "provenance_ai_detected": provenance_override,
            "provenance_tool": provenance.get("source_tool"),
            "manipulation_type": manipulation_type,
            "face_detected": regions["face_detected"],
            "face_synthetic_score": face_synthetic_score,
            "background_synthetic_score": background_synthetic_score,
            "global_synthetic_score": global_synthetic_score,
            "ai_detector_score": global_res["p_ai"],
            "siglip_score": global_res["p_df"],
            "vit_ai_score": global_res["p_vit_combined"],
            "boundary_ela_ratio": ela_metrics["boundary_ela_ratio"],
            "ela_stats": ela_metrics,
            "face_raw": face_res,
            "global_raw": global_res,
            "background_regions": bg_results,
        }

        return {
            "verdict": verdict,
            "synthetic_probability": synthetic_probability,
            "manipulation_type": manipulation_type,
            "signal_breakdown": signal_breakdown,
        }
