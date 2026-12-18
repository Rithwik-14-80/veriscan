"""Image forensics helpers for ELA heatmaps, 2D FFT frequency spectra, and metadata."""

import base64
from datetime import datetime, timezone
import hashlib
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image


def _serialize_exif_value(value: Any) -> Any:
    """Convert PIL EXIF values into JSON-serializable primitives."""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace").strip("\x00")
        except Exception:
            return base64.b64encode(value).decode("ascii")
    if isinstance(value, (list, tuple)):
        return [_serialize_exif_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_exif_value(v) for k, v in value.items()}
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        denom = value.denominator
        return round(float(value.numerator) / float(denom), 6) if denom else 0.0
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def extract_file_details(
    raw_bytes: bytes,
    filename: str,
    pil_image: Image.Image,
) -> dict[str, Any]:
    """Extract filename, resolution, SHA-256 hash, EXIF metadata, and UTC timestamp."""
    width, height = pil_image.size
    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()

    exif_info: dict[str, Any] = {}
    exif_data = pil_image.getexif()
    if exif_data:
        for tag_id, value in exif_data.items():
            tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
            exif_info[str(tag_name)] = _serialize_exif_value(value)
        # Include standard Exif sub-IFD tags (e.g., DateTimeOriginal, ExposureTime).
        try:
            sub_ifd = exif_data.get_ifd(0x8769)
            for tag_id, value in sub_ifd.items():
                tag_name = ExifTags.TAGS.get(tag_id, f"ExifTag_{tag_id}")
                exif_info[str(tag_name)] = _serialize_exif_value(value)
        except Exception:
            pass

    return {
        "filename": filename,
        "resolution": f"{width}x{height}",
        "width": width,
        "height": height,
        "format": pil_image.format or "UNKNOWN",
        "file_size_bytes": len(raw_bytes),
        "sha256_hash": sha256_hash,
        "exif_info": exif_info,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def downscale_rgb_for_analysis(image_rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Downscale oversized images once to max_side on longest axis for fast ELA/FFT/OpenCV passes."""
    h, w = image_rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return image_rgb
    scale = max_side / float(long_side)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    return np.ascontiguousarray(
        cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.uint8,
    )


def generate_ela_heatmap_base64(image_rgb: np.ndarray, quality: int = 90) -> str:
    """Compute OpenCV Error Level Analysis heatmap blended onto the original image."""
    image_rgb = downscale_rgb_for_analysis(image_rgb, max_side=1024)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image for Error Level Analysis.")

    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if recompressed is None:
        raise RuntimeError("Failed to decode recompressed image for Error Level Analysis.")

    diff = cv2.absdiff(bgr, recompressed)
    # Peak per-pixel channel difference preserves chroma compression anomalies.
    ela_intensity = np.max(diff, axis=2).astype(np.float32)

    scale_max = float(np.percentile(ela_intensity, 99.5))
    if scale_max > 0.0:
        ela_scaled = np.clip((ela_intensity / scale_max) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        ela_scaled = np.zeros_like(ela_intensity, dtype=np.uint8)

    heatmap_bgr = cv2.applyColorMap(ela_scaled, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(bgr, 0.55, heatmap_bgr, 0.45, 0.0)

    ok_png, png_buffer = cv2.imencode(".png", blended)
    if not ok_png:
        raise RuntimeError("Failed to encode ELA heatmap as PNG.")

    encoded_b64 = base64.b64encode(png_buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded_b64}"


def encode_rgb_jpeg_base64(image_rgb: np.ndarray, quality: int = 90) -> str:
    """Encode an RGB numpy image as a base64 JPEG data URI."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode frame thumbnail as JPEG.")
    encoded_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded_b64}"


def extract_video_frames(
    video_path: str,
    max_frames: int = 10,
    max_duration_seconds: float = 15.0,
) -> dict[str, Any]:
    """Validate video duration and extract up to max_frames evenly spaced RGB frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open video file. Unsupported or corrupted video stream.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if fps > 0.0 and total_frames > 0:
            duration_seconds = total_frames / fps
            if duration_seconds > max_duration_seconds:
                raise ValueError(
                    f"Video duration ({duration_seconds:.2f}s) exceeds the {max_duration_seconds:.0f}-second limit."
                )

            sample_count = min(max_frames, total_frames)
            raw_indices = np.linspace(0, total_frames - 1, num=sample_count, dtype=int).tolist()
            target_indices = list(dict.fromkeys(raw_indices))

            frames: list[dict[str, Any]] = []
            for idx in target_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts_sec = pos_ms / 1000.0 if pos_ms > 0.0 else (idx / fps)
                if width == 0 or height == 0:
                    height, width = frame_bgr.shape[:2]
                frames.append(
                    {
                        "frame_index": idx,
                        "timestamp_seconds": round(ts_sec, 2),
                        "timestamp": f"{ts_sec:.2f}s",
                        "image_rgb": cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                    }
                )
        else:
            # Fallback for containers lacking frame count/FPS metadata (e.g., some WebM streams).
            decoded: list[tuple[int, float, np.ndarray]] = []
            idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                ts_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                if ts_sec > max_duration_seconds:
                    raise ValueError(
                        f"Video duration exceeds the {max_duration_seconds:.0f}-second limit."
                    )
                if width == 0 or height == 0:
                    height, width = frame_bgr.shape[:2]
                decoded.append((idx, ts_sec, frame_bgr))
                idx += 1

            if not decoded:
                raise ValueError("No readable video frames found in the uploaded file.")

            duration_seconds = decoded[-1][1]
            sample_count = min(max_frames, len(decoded))
            pick_positions = list(
                dict.fromkeys(np.linspace(0, len(decoded) - 1, num=sample_count, dtype=int).tolist())
            )
            frames = [
                {
                    "frame_index": decoded[p][0],
                    "timestamp_seconds": round(decoded[p][1], 2),
                    "timestamp": f"{decoded[p][1]:.2f}s",
                    "image_rgb": cv2.cvtColor(decoded[p][2], cv2.COLOR_BGR2RGB),
                }
                for p in pick_positions
            ]

        if not frames:
            raise ValueError("Could not extract any frames from the uploaded video.")

        return {
            "frames": frames,
            "width": width,
            "height": height,
            "fps": round(fps, 2) if fps > 0.0 else None,
            "total_frames": total_frames if total_frames > 0 else len(frames),
            "duration_seconds": round(duration_seconds, 2),
        }
    finally:
        cap.release()


def compute_frequency_spectrum(
    image_rgb: np.ndarray,
    num_bins: int = 32,
) -> dict[str, Any]:
    """Compute 2D FFT log-magnitude spectrum and radial azimuthal profile for charting."""
    image_rgb = downscale_rgb_for_analysis(image_rgb, max_side=1024)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    f_transform = np.fft.fft2(gray)
    f_shifted = np.fft.fftshift(f_transform)
    magnitude = np.log1p(np.abs(f_shifted))

    rows, cols = gray.shape
    cy, cx = rows / 2.0, cols / 2.0
    max_radius = max(min(cy, cx), 1.0)

    y_idx, x_idx = np.indices((rows, cols))
    radii = np.hypot(x_idx - cx, y_idx - cy)
    norm_radii = radii / max_radius

    in_circle = norm_radii <= 1.0
    bin_indices = np.clip((norm_radii[in_circle] * num_bins).astype(np.int32), 0, num_bins - 1)
    mag_values = magnitude[in_circle]

    counts = np.bincount(bin_indices, minlength=num_bins)
    sums = np.bincount(bin_indices, weights=mag_values, minlength=num_bins)
    radial_means = np.divide(sums, counts, out=np.zeros(num_bins, dtype=np.float64), where=counts > 0)

    radial_profile = [
        {
            "bin": idx,
            "normalized_frequency": round((idx + 0.5) / num_bins, 4),
            "magnitude": round(float(radial_means[idx]), 4),
        }
        for idx in range(num_bins)
    ]

    low_mask = norm_radii <= 0.25
    high_mask = (norm_radii > 0.5) & (norm_radii <= 1.0)
    low_energy = float(np.mean(magnitude[low_mask])) if np.any(low_mask) else 0.0
    high_energy = float(np.mean(magnitude[high_mask])) if np.any(high_mask) else 0.0

    return {
        "radial_profile": radial_profile,
        "summary": {
            "mean_magnitude": round(float(np.mean(magnitude)), 4),
            "max_magnitude": round(float(np.max(magnitude)), 4),
            "low_freq_energy": round(low_energy, 4),
            "high_freq_energy": round(high_energy, 4),
            "high_to_low_ratio": round(high_energy / low_energy, 4) if low_energy > 0.0 else 0.0,
        },
    }


def compute_perimeter_forensics(
    image_rgb: np.ndarray,
    quality: int = 90,
) -> dict[str, Any]:
    """Compute center-vs-border high-pass noise residual variance and ELA differentials for outpainting detection."""
    image_rgb = downscale_rgb_for_analysis(image_rgb, max_side=1024)
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    canny_edges = cv2.Canny(gray_u8, 60, 150)

    # SRM-style high-pass residual highlights subtle generative smoothing / synthetic grain shifts.
    residual = cv2.Laplacian(gray_u8, cv2.CV_64F)
    # Local edge/texture gradient magnitude prevents plain painted walls vs. patterned
    # clothing from causing false-positive raw ELA contrast alerts.
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        ela_map = (
            np.max(cv2.absdiff(bgr, recompressed), axis=2).astype(np.float32)
            if recompressed is not None
            else np.zeros((h, w), dtype=np.float32)
        )
    else:
        ela_map = np.zeros((h, w), dtype=np.float32)

    # 5 spatial zones: middle 50% center + 22% outer borders
    cx0, cy0 = int(w * 0.25), int(h * 0.25)
    cx1, cy1 = max(cx0 + 16, int(w * 0.75)), max(cy0 + 16, int(h * 0.75))
    bw = max(16, int(w * 0.22))
    bh = max(16, int(h * 0.22))

    zones = {
        "center_subject": (cx0, cy0, cx1, cy1),
        "left_border": (0, 0, bw, h),
        "right_border": (w - bw, 0, w, h),
        "top_border": (0, 0, w, bh),
        "bottom_border": (0, h - bh, w, h),
    }

    center_res = residual[cy0:cy1, cx0:cx1]
    center_ela = ela_map[cy0:cy1, cx0:cx1]
    center_grad = grad_mag[cy0:cy1, cx0:cx1]
    c_noise_var = float(np.var(center_res))
    c_ela_mean = float(np.mean(center_ela))
    c_ela_var = float(np.var(center_ela))
    c_grad_mean = max(4.0, float(np.mean(center_grad)))
    c_ela_norm = c_ela_mean / c_grad_mean

    border_diffs: dict[str, dict[str, Any]] = {}
    seam_components: list[float] = []
    ignored_low_texture_strips: list[str] = []

    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[cy0:cy1, cx0:cx1] = True
    outer_ring_mask = ~center_mask
    if np.any(outer_ring_mask):
        ring_lap_var = float(np.var(residual[outer_ring_mask]))
        ring_edge_ratio = float(np.count_nonzero(canny_edges[outer_ring_mask])) / float(np.count_nonzero(outer_ring_mask))
    else:
        ring_lap_var = 0.0
        ring_edge_ratio = 0.0

    for name, (x0, y0, x1, y1) in zones.items():
        if name == "center_subject":
            continue
        b_res = residual[y0:y1, x0:x1]
        b_ela = ela_map[y0:y1, x0:x1]
        b_grad = grad_mag[y0:y1, x0:x1]
        b_edges = canny_edges[y0:y1, x0:x1]
        b_noise_var = float(np.var(b_res)) if b_res.size else c_noise_var
        b_edge_ratio = float(np.count_nonzero(b_edges)) / float(max(1, b_edges.size))
        is_low_texture = (b_noise_var < 85.0) or (b_edge_ratio < 0.035)
        if is_low_texture:
            ignored_low_texture_strips.append(name)
        b_ela_mean = float(np.mean(b_ela)) if b_ela.size else c_ela_mean
        b_ela_var = float(np.var(b_ela)) if b_ela.size else c_ela_var
        b_grad_mean = max(4.0, float(np.mean(b_grad))) if b_grad.size else c_grad_mean
        b_ela_norm = b_ela_mean / b_grad_mean

        noise_var_ratio = max(b_noise_var, c_noise_var) / max(min(b_noise_var, c_noise_var), 1.0)
        ela_mean_diff = abs(b_ela_mean - c_ela_mean)
        norm_ela_diff = abs(b_ela_norm - c_ela_norm)
        ela_var_ratio = max(b_ela_var, c_ela_var) / max(min(b_ela_var, c_ela_var), 0.15)

        # Combine gradient-normalized ELA discrepancy with noise floor ratio;
        # flat low-texture borders (e.g., walls, ceilings, bokeh) never count as real seam evidence.
        noise_term = min(40.0, max(0.0, (noise_var_ratio - 1.45) * 14.0))
        norm_ela_term = min(45.0, max(0.0, (norm_ela_diff - 0.03) * 260.0))
        textured_raw_bonus = (
            min(15.0, max(0.0, (ela_mean_diff - 0.35) * 20.0))
            if min(b_grad_mean, c_grad_mean) >= 9.0
            else 0.0
        )
        ela_var_bonus = min(15.0, max(0.0, (ela_var_ratio - 1.75) * 8.0))
        ela_term = min(60.0, norm_ela_term + textured_raw_bonus + ela_var_bonus)
        raw_zone_seam = round(min(100.0, noise_term + ela_term), 2)
        zone_seam = 0.0 if is_low_texture else raw_zone_seam
        if not is_low_texture:
            seam_components.append(zone_seam)

        border_diffs[name] = {
            "noise_var": round(b_noise_var, 2),
            "laplacian_var": round(b_noise_var, 2),
            "edge_ratio": round(b_edge_ratio, 4),
            "is_low_texture": is_low_texture,
            "noise_var_ratio": round(noise_var_ratio, 3),
            "ela_mean": round(b_ela_mean, 3),
            "ela_mean_diff": round(ela_mean_diff, 3),
            "norm_ela_diff": round(norm_ela_diff, 4),
            "ela_var_ratio": round(ela_var_ratio, 3),
            "grad_mean": round(b_grad_mean, 2),
            "zone_seam_score": zone_seam,
        }

    top2_seams = sorted(seam_components, reverse=True)[:2]
    outpaint_seam_score = round(sum(top2_seams) / max(1, len(top2_seams)), 2) if top2_seams else 0.0
    textured_ela_diffs = [
        b["ela_mean_diff"] for b in border_diffs.values() if not b["is_low_texture"]
    ]

    return {
        "center_stats": {
            "noise_var": round(c_noise_var, 2),
            "ela_mean": round(c_ela_mean, 3),
            "ela_var": round(c_ela_var, 3),
        },
        "outer_ring_stats": {
            "laplacian_var": round(ring_lap_var, 2),
            "edge_ratio": round(ring_edge_ratio, 4),
            "is_low_texture": (ring_lap_var < 85.0) or (ring_edge_ratio < 0.035),
        },
        "borders": border_diffs,
        "ignored_low_texture_strips": ignored_low_texture_strips,
        "outpaint_seam_score": outpaint_seam_score,
        "max_ela_mean_diff": round(max(textured_ela_diffs, default=0.0), 3),
        "max_noise_var_ratio": round(max((b["noise_var_ratio"] for b in border_diffs.values()), default=1.0), 3),
    }
