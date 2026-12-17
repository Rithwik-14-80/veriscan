"""Raw-byte C2PA, IPTC, XMP, and EXIF provenance inspection."""

import json
import logging
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import c2pa
from PIL import Image

logger = logging.getLogger("veriscan.metadata")

EXPLICIT_AI_SIGNATURES: list[tuple[str, str]] = [
    ("made with google ai", "Google AI"),
    ("gemini", "Google Gemini"),
    ("imagen", "Google Imagen"),
    ("trainedalgorithmicmedia", "IPTC trainedAlgorithmicMedia"),
    ("compositewithtrainedalgorithmicmedia", "IPTC compositeWithTrainedAlgorithmicMedia"),
    ("dall-e", "OpenAI DALL-E"),
    ("openai", "OpenAI"),
    ("firefly", "Adobe Firefly"),
    ("midjourney", "Midjourney"),
    ("stable diffusion", "Stable Diffusion"),
]

RAW_PROVENANCE_MARKERS = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "made with google ai",
    "google",
    "gemini",
    "imagen",
    "c2pa",
    "jumbf",
)


def _walk_json_strings(node: Any) -> list[str]:
    """Flatten all string values inside a parsed C2PA JSON tree."""
    collected: list[str] = []
    if isinstance(node, str):
        collected.append(node)
    elif isinstance(node, dict):
        for v in node.values():
            collected.extend(_walk_json_strings(v))
    elif isinstance(node, list):
        for item in node:
            collected.extend(_walk_json_strings(item))
    return collected


def _read_c2pa_from_raw_bytes(raw_bytes: bytes, filename: str) -> dict[str, Any]:
    """Save raw original bytes to a temp file preserving extension and read C2PA manifest."""
    result: dict[str, Any] = {
        "has_manifest": False,
        "validation_state": None,
        "signer_organization": None,
        "claim_generator": None,
        "digital_source_types": [],
        "validation_errors": [],
        "raw_strings": [],
        "reader_error": None,
    }

    suffix = Path(filename).suffix.lower() or ".jpg"
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            temp_path = tmp.name

        with c2pa.Reader(temp_path) as reader:
            raw_json = reader.json()
            manifest_store = json.loads(raw_json) if raw_json else {}
            validation_state = (
                str(reader.get_validation_state())
                if hasattr(reader, "get_validation_state")
                else None
            )
    except Exception as exc:
        logger.info("C2PA inspection for '%s': %s: %s", filename, type(exc).__name__, exc)
        result["reader_error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    active_id = manifest_store.get("active_manifest")
    manifests = manifest_store.get("manifests", {})
    active = manifests.get(active_id, {}) if isinstance(manifests, dict) else {}

    sig_info = active.get("signature_info", {}) if isinstance(active, dict) else {}
    signer_org = (
        sig_info.get("issuer")
        or sig_info.get("organization")
        or sig_info.get("common_name")
    )

    claim_gen = active.get("claim_generator") if isinstance(active, dict) else None
    if not claim_gen and isinstance(active.get("claim_generator_info"), list) and active["claim_generator_info"]:
        first = active["claim_generator_info"][0]
        if isinstance(first, dict):
            claim_gen = first.get("name")

    all_strings = _walk_json_strings(active)
    source_types = [
        s for s in all_strings
        if "digitalsourcetype" in s.lower()
        or "algorithmicmedia" in s.lower()
        or "digitalcapture" in s.lower()
    ]

    val_status = manifest_store.get("validation_status", [])
    val_errors = [
        str(item.get("explanation") or item.get("code"))
        for item in val_status
        if isinstance(item, dict) and (item.get("explanation") or item.get("code"))
    ]

    result.update(
        {
            "has_manifest": bool(active),
            "validation_state": validation_state,
            "signer_organization": signer_org,
            "claim_generator": claim_gen,
            "digital_source_types": list(dict.fromkeys(source_types)),
            "validation_errors": val_errors,
            "raw_strings": all_strings,
        }
    )
    logger.info(
        "C2PA manifest found in '%s': signer=%s, generator=%s, sources=%s",
        filename,
        signer_org,
        claim_gen,
        result["digital_source_types"],
    )
    return result


def inspect_raw_provenance(raw_bytes: bytes, filename: str) -> dict[str, Any]:
    """Inspect raw original uploaded bytes for C2PA, IPTC, and XMP AI provenance BEFORE Pillow."""
    c2pa_info = _read_c2pa_from_raw_bytes(raw_bytes, filename)

    decoded_latin1 = raw_bytes.decode("latin-1", errors="ignore")
    lowered_raw = decoded_latin1.lower()

    raw_markers_found = [marker for marker in RAW_PROVENANCE_MARKERS if marker in lowered_raw]

    xmp_blocks = [
        m.group(0).decode("utf-8", errors="ignore")
        for m in re.finditer(rb"<x:xmpmeta[\s\S]*?</x:xmpmeta>", raw_bytes, flags=re.IGNORECASE)
    ]
    xmp_text_lower = "\n".join(xmp_blocks).lower()

    xmp_ai_tools: list[str] = []
    for needle, tool_label in EXPLICIT_AI_SIGNATURES:
        if needle in lowered_raw and tool_label not in xmp_ai_tools:
            xmp_ai_tools.append(tool_label)

    # Contextual "Google" check inside XMP blocks (avoids false positives from Pixel EXIF Make="Google").
    if "google" in xmp_text_lower and "Google" not in " ".join(xmp_ai_tools):
        xmp_ai_tools.append("Google AI (XMP)")

    c2pa_text = " ".join(
        [
            str(c2pa_info.get("signer_organization") or ""),
            str(c2pa_info.get("claim_generator") or ""),
            *c2pa_info.get("digital_source_types", []),
            *c2pa_info.get("raw_strings", []),
        ]
    ).lower()

    has_composite_source = (
        "compositewithtrainedalgorithmicmedia" in c2pa_text
        or "compositewithtrainedalgorithmicmedia" in lowered_raw
    )
    has_full_ai_source = (
        ("trainedalgorithmicmedia" in c2pa_text and not has_composite_source)
        or ("trainedalgorithmicmedia" in lowered_raw and not has_composite_source)
    )

    c2pa_ai_hit = False
    c2pa_tool: str | None = None
    if c2pa_info["has_manifest"]:
        if has_composite_source or has_full_ai_source:
            c2pa_ai_hit = True
        for needle, tool_label in EXPLICIT_AI_SIGNATURES:
            if needle in c2pa_text:
                c2pa_ai_hit = True
                c2pa_tool = tool_label
                break
        if "google" in c2pa_text:
            c2pa_ai_hit = True
            c2pa_tool = c2pa_tool or "Google AI"

    provenance_ai_detected = bool(c2pa_ai_hit or xmp_ai_tools)
    if has_composite_source:
        provenance_scope = "composite_ai"
    elif provenance_ai_detected:
        provenance_scope = "full_ai"
    else:
        provenance_scope = "none"

    source_tool = c2pa_tool or (xmp_ai_tools[0] if xmp_ai_tools else None)
    if c2pa_ai_hit and not source_tool:
        source_tool = (
            c2pa_info.get("signer_organization")
            or c2pa_info.get("claim_generator")
            or "C2PA Generative AI"
        )

    if c2pa_ai_hit:
        if source_tool and "google" in source_tool.lower():
            status_label = "Verified Google AI Manifest"
        else:
            status_label = f"Verified AI Manifest ({source_tool})"
    elif xmp_ai_tools:
        status_label = f"AI Provenance Tag ({', '.join(xmp_ai_tools)})"
    elif c2pa_info["has_manifest"]:
        status_label = "C2PA Manifest Present (Non-AI)"
    else:
        status_label = "No Manifest / Stripped"

    return {
        "provenance_ai_detected": provenance_ai_detected,
        "provenance_scope": provenance_scope,
        "status_label": status_label,
        "source_tool": source_tool,
        "c2pa": {
            "has_manifest": c2pa_info["has_manifest"],
            "validation_state": c2pa_info["validation_state"],
            "signer_organization": c2pa_info["signer_organization"],
            "claim_generator": c2pa_info["claim_generator"],
            "digital_source_types": c2pa_info["digital_source_types"],
            "validation_errors": c2pa_info["validation_errors"],
            "reader_error": c2pa_info["reader_error"],
        },
        "xmp_exif_ai_matches": xmp_ai_tools,
        "raw_markers_found": raw_markers_found,
    }


EDITING_SOFTWARE_TOKENS = (
    "photoshop",
    "lightroom",
    "gimp",
    "snapseed",
    "picsart",
    "facetune",
    "meitu",
    "remini",
    "faceapp",
    "deepfake",
    "faceswap",
    "simswap",
    "roop",
    "midjourney",
    "dall-e",
    "stable diffusion",
    "imagen",
    "gemini",
    "firefly",
    "comfyui",
    "automatic1111",
)


def inspect_oem_camera_exif(
    pil_image: Image.Image,
    exif_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether intact native smartphone/DSLR EXIF ISP headers exist with zero editing/AI tags."""
    merged: dict[str, Any] = dict(exif_info or {})
    if not merged and pil_image is not None:
        try:
            exif_data = pil_image.getexif()
            if exif_data:
                from PIL import ExifTags

                for tag_id, value in exif_data.items():
                    merged[str(ExifTags.TAGS.get(tag_id, tag_id))] = value
                try:
                    sub_ifd = exif_data.get_ifd(0x8769)
                    for tag_id, value in sub_ifd.items():
                        merged[str(ExifTags.TAGS.get(tag_id, tag_id))] = value
                except Exception:
                    pass
        except Exception:
            pass

    lowered_blob_parts: list[str] = []
    for k, v in merged.items():
        if str(k).lower() in {"software", "processingsoftware", "artist", "imagedescription", "hostcomputer"}:
            lowered_blob_parts.append(str(v).lower())
    for k, v in (pil_image.info or {}).items() if pil_image is not None else []:
        if isinstance(v, (str, bytes)):
            txt = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else v
            lowered_blob_parts.append(f"{k}:{txt}".lower())

    software_text = " ".join(lowered_blob_parts)
    editing_hits = [tok for tok in EDITING_SOFTWARE_TOKENS if tok in software_text]

    make = str(merged.get("Make") or "").strip()
    model = str(merged.get("Model") or "").strip()
    isp_checks = {
        "Make": bool(make),
        "Model": bool(model),
        "ExposureTime": bool(merged.get("ExposureTime")),
        "FNumber": bool(merged.get("FNumber")),
        "ISOSpeedRatings": bool(merged.get("ISOSpeedRatings") or merged.get("PhotographicSensitivity")),
        "DateTimeOriginal": bool(merged.get("DateTimeOriginal")),
    }
    isp_count = sum(
        1
        for key in ("ExposureTime", "FNumber", "ISOSpeedRatings", "DateTimeOriginal")
        if isp_checks[key]
    )
    intact = bool(make and model and isp_count >= 3 and not editing_hits)

    return {
        "intact": intact,
        "make": make or None,
        "model": model or None,
        "camera_fields_present": [k for k, ok in isp_checks.items() if ok],
        "editing_software_found": editing_hits,
    }


def scan_pil_exif_for_ai(pil_image: Image.Image, exif_info: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    """Supplement raw-byte provenance with decoded PIL info/EXIF tags and OEM camera corroboration."""
    oem_camera = inspect_oem_camera_exif(pil_image, exif_info)

    if provenance.get("provenance_ai_detected"):
        updated = dict(provenance)
        updated["oem_camera_exif"] = oem_camera
        return updated

    candidates: list[str] = []
    for key, val in (pil_image.info or {}).items():
        if isinstance(val, bytes):
            candidates.append(f"{key}: {val.decode('utf-8', errors='ignore')}")
        elif isinstance(val, (str, int, float)):
            candidates.append(f"{key}: {val}")
    for key, val in (exif_info or {}).items():
        candidates.append(f"{key}: {val}")

    lowered = "\n".join(candidates).lower()
    hits = [
        tool_label
        for needle, tool_label in EXPLICIT_AI_SIGNATURES
        if needle in lowered
    ]
    if hits:
        updated = dict(provenance)
        updated["provenance_ai_detected"] = True
        updated["provenance_scope"] = (
            "composite_ai"
            if "compositewithtrainedalgorithmicmedia" in lowered
            else "full_ai"
        )
        updated["source_tool"] = hits[0]
        updated["status_label"] = f"AI Provenance Tag ({', '.join(hits)})"
        updated["xmp_exif_ai_matches"] = list(dict.fromkeys([*provenance.get("xmp_exif_ai_matches", []), *hits]))
        updated["oem_camera_exif"] = oem_camera
        return updated

    updated = dict(provenance)
    updated["oem_camera_exif"] = oem_camera
    return updated
