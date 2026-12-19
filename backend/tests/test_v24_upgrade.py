"""Verification tests for VeriScan v2.4.0 calibration, parity, user profile, and account deletion."""

import io
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import ScanRecord, SessionLocal, User, init_db  # noqa: E402
import forensics  # noqa: E402
import main as backend_main  # noqa: E402
from routers import user_routes  # noqa: E402
from services import auth as auth_service  # noqa: E402
from services.detector import (  # noqa: E402
    DETECTOR_LOGIC_VERSION,
    DeepfakeDetector,
    analyze_pil_image,
    compute_stage1_scores,
    evaluate_stage2_decision,
    extract_textured_background_strips,
)


def _make_png_bytes(width: int = 320, height: int = 320, color: tuple[int, int, int] = (90, 120, 140)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_user_profile_and_account_deletion(monkeypatch):
    init_db()

    uid_a = f"uid-prof-a-{uuid.uuid4().hex[:8]}"
    uid_b = f"uid-prof-b-{uuid.uuid4().hex[:8]}"
    token_map = {
        "tok-a": {
            "uid": uid_a,
            "email": f"alice.{uid_a}@example.com",
            "name": "Alice Test",
            "picture": "https://example.com/avatar-a.png",
            "email_verified": True,
        },
        "tok-b": {
            "uid": uid_b,
            "email": f"bob.{uid_b}@example.com",
            "name": "Bob Test",
            "email_verified": True,
        },
    }
    deleted_firebase_uids = []

    def fake_verify(token: str, check_revoked: bool = True):
        assert check_revoked is True
        if token not in token_map:
            raise ValueError("Invalid token")
        return token_map[token]

    monkeypatch.setattr(auth_service.firebase_auth, "verify_id_token", fake_verify)
    monkeypatch.setattr(auth_service, "init_firebase", lambda: None)
    monkeypatch.setattr(backend_main, "init_firebase", lambda: None)
    monkeypatch.setattr(user_routes, "init_firebase", lambda: None)
    monkeypatch.setattr(user_routes.firebase_auth, "delete_user", lambda uid: deleted_firebase_uids.append(uid))

    class StubDetector:
        is_ready = True

    monkeypatch.setattr(backend_main.app.state, "detector", StubDetector(), raising=False)

    with TestClient(backend_main.app) as client:
        # 1. Unauthenticated access must fail with 401
        assert client.get("/api/v1/user/profile").status_code == 401
        assert client.delete("/api/v1/user/account", headers={"X-Confirm-Delete": "DELETE"}).status_code == 401

        # 2. Seed User A & User B records via profile auto-upsert + scan records
        prof_a_empty = client.get("/api/v1/user/profile", headers={"Authorization": "Bearer tok-a"})
        assert prof_a_empty.status_code == 200
        assert prof_a_empty.json()["total_scans"] == 0
        assert prof_a_empty.json()["photo_url"] == "https://example.com/avatar-a.png"

        assert client.get("/api/v1/user/profile", headers={"Authorization": "Bearer tok-b"}).status_code == 200

        db = SessionLocal()
        try:
            db.add(
                ScanRecord(
                    id=str(uuid.uuid4()),
                    user_id=uid_a,
                    filename="real.jpg",
                    media_type="image",
                    verdict="Authentic",
                    synthetic_probability=14.2,
                    manipulation_type="None Detected",
                    sha256="a" * 64,
                )
            )
            db.add(
                ScanRecord(
                    id=str(uuid.uuid4()),
                    user_id=uid_a,
                    filename="fake.jpg",
                    media_type="image",
                    verdict="Manipulated / Fully AI-Generated",
                    synthetic_probability=92.4,
                    manipulation_type="Full-Frame AI Generation",
                    sha256="b" * 64,
                )
            )
            db.add(
                ScanRecord(
                    id=str(uuid.uuid4()),
                    user_id=uid_b,
                    filename="bob.jpg",
                    media_type="image",
                    verdict="Authentic",
                    synthetic_probability=9.0,
                    manipulation_type="None Detected",
                    sha256="c" * 64,
                )
            )
            db.commit()
        finally:
            db.close()

        # 3. Profile returns accurate per-user stats without cross-user leakage
        prof_a = client.get("/api/v1/user/profile", headers={"Authorization": "Bearer tok-a"}).json()
        assert prof_a["uid"] == uid_a
        assert prof_a["total_scans"] == 2
        assert prof_a["authentic_count"] == 1
        assert prof_a["ai_count"] == 1
        assert prof_a["last_scan_at"] is not None

        # 4. Account deletion requires X-Confirm-Delete: DELETE
        r_missing_hdr = client.delete("/api/v1/user/account", headers={"Authorization": "Bearer tok-a"})
        assert r_missing_hdr.status_code == 400

        r_wrong_hdr = client.delete(
            "/api/v1/user/account",
            headers={"Authorization": "Bearer tok-a", "X-Confirm-Delete": "yes"},
        )
        assert r_wrong_hdr.status_code == 400

        # 5. Confirmed deletion wipes User A DB rows & Firebase UID while keeping User B intact
        auth_service._user_scan_timestamps[uid_a] = [1000.0]
        r_del = client.delete(
            "/api/v1/user/account",
            headers={"Authorization": "Bearer tok-a", "X-Confirm-Delete": "DELETE"},
        )
        assert r_del.status_code == 200
        assert r_del.json()["deleted_db"] is True
        assert r_del.json()["deleted_firebase"] is True
        assert deleted_firebase_uids == [uid_a]
        assert uid_a not in auth_service._user_scan_timestamps

        db = SessionLocal()
        try:
            assert db.query(User).filter(User.id == uid_a).count() == 0
            assert db.query(ScanRecord).filter(ScanRecord.user_id == uid_a).count() == 0
            assert db.query(User).filter(User.id == uid_b).count() == 1
            assert db.query(ScanRecord).filter(ScanRecord.user_id == uid_b).count() == 1

            # Cleanup User B synthetic test rows
            db.query(ScanRecord).filter(ScanRecord.user_id == uid_b).delete(synchronize_session=False)
            db.query(User).filter(User.id == uid_b).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()


def test_upload_validation_rejects_bad_magic_and_large_files(monkeypatch):
    init_db()
    uid = f"uid-val-{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(
        auth_service.firebase_auth,
        "verify_id_token",
        lambda token, check_revoked=True: {
            "uid": uid,
            "email": f"{uid}@example.com",
            "name": "Validator",
            "email_verified": True,
        },
    )
    monkeypatch.setattr(auth_service, "init_firebase", lambda: None)
    monkeypatch.setattr(backend_main, "init_firebase", lambda: None)

    class StubDetector:
        is_ready = True

    monkeypatch.setattr(backend_main.app.state, "detector", StubDetector(), raising=False)

    with TestClient(backend_main.app) as client:
        r_bad_bytes = client.post(
            "/api/v1/analyze",
            headers={"Authorization": "Bearer valid"},
            files={"file": ("not_an_image.png", b"not-a-real-image-payload", "image/png")},
        )
        assert r_bad_bytes.status_code in (400, 415)

        r_ext_bad = client.post(
            "/api/v1/extension/analyze",
            files={"file": ("bad.png", b"<html>nope</html>", "image/png")},
        )
        assert r_ext_bad.status_code in (400, 415)

        oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (10 * 1024 * 1024 + 32))
        r_big = client.post(
            "/api/v1/extension/analyze",
            files={"file": ("huge.png", oversized, "image/png")},
        )
        assert r_big.status_code == 413

        db = SessionLocal()
        try:
            db.query(User).filter(User.id == uid).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()


def test_detector_v33_smaug_and_dual_face(monkeypatch):
    assert DETECTOR_LOGIC_VERSION == "3.3.0"
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    import threading

    # 1a. Smaug Primary (0.75 / 0.25 + max boost >= 0.68)
    s1_smaug = compute_stage1_scores(
        p_primary=0.72,
        p_secondary=0.10,
        primary_is_smaug=True,
        p_face_v2=None,
        p_face_v1=None,
        face_min_px=0,
        face_area_ratio=0.0,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=False,
    )
    assert s1_smaug["whole_score"] == 0.72
    assert s1_smaug["stage1_score"] == 0.72

    # 1b. Clear Face-Swap Boost (movie crop >= 85px, max >= 0.72, min >= 0.38)
    s1_swap = compute_stage1_scores(
        p_primary=0.20,
        p_secondary=0.25,
        primary_is_smaug=True,
        p_face_v2=0.82,
        p_face_v1=0.42,
        face_min_px=110,
        face_area_ratio=0.08,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=False,
    )
    assert s1_swap["face_score"] == 0.82
    assert s1_swap["stage1_score"] == 0.82

    # 1c. Distant Mirror-Selfie Guard (< 95px & < 3% area, only 1 face model high -> capped 0.48)
    s1_mirror = compute_stage1_scores(
        p_primary=0.12,
        p_secondary=0.18,
        primary_is_smaug=True,
        p_face_v2=0.92,
        p_face_v1=0.20,
        face_min_px=80,
        face_area_ratio=0.015,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=False,
    )
    assert s1_mirror["face_score"] == 0.48

    # 1d. Gentle OEM EXIF stabilizer (* 0.80 when < 0.78)
    s1_exif = compute_stage1_scores(
        p_primary=0.50,
        p_secondary=0.50,
        primary_is_smaug=True,
        p_face_v2=None,
        p_face_v1=None,
        face_min_px=0,
        face_area_ratio=0.0,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=True,
    )
    assert abs(s1_exif["stage1_score"] - 0.40) < 1e-4

    # 2. Waterfall execution via analyze_image_spatial
    detector = DeepfakeDetector.__new__(DeepfakeDetector)
    detector.device = "cpu"
    detector.primary_model_id = "abacusai/Smaug-AI-Image-Detector"
    detector._executor = ThreadPoolExecutor(max_workers=2)
    detector._bytes_cache = OrderedDict()
    detector._cache_lock = threading.Lock()

    smooth_rgb = np.full((1000, 1000, 3), 180, dtype=np.uint8)
    smooth_pil = Image.fromarray(smooth_rgb)

    stage2_calls = []

    def track_stage2_bg(crops):
        stage2_calls.append(len(crops))
        return 0.76

    monkeypatch.setattr(detector, "_infer_stage2_bg", track_stage2_bg)
    monkeypatch.setattr(
        detector,
        "_infer_raiw",
        lambda _pil: {"detected": False, "confidence": 0.0, "label": "unknown", "prob": 0.0},
    )

    # Case A: Stage 1 >= 0.58 (face swap) -> HARD EXIT, never runs Stage 2
    monkeypatch.setattr(
        detector,
        "_detect_closeup_face",
        lambda _pil, _arr: {
            "face_detected": True,
            "closeup_qualified": True,
            "face_detector_used": "mtcnn",
            "face_box_px": [250, 150, 470, 370],
            "face_min_px": 220,
            "face_area_ratio": 0.18,
            "face_crop": smooth_pil,
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_stage1_models",
        lambda _rgb, _views, face_crop: {
            "primary_is_smaug": True,
            "p_primary": 0.25,
            "p_secondary": 0.30,
            "p_face_v2": 0.88 if face_crop is not None else None,
            "p_face_v1": 0.45 if face_crop is not None else None,
        },
    )
    res_stage1_ai = detector.analyze_image_spatial(
        rgb_pil=smooth_pil,
        image_rgb=smooth_rgb,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        label="gan_face.jpg",
    )
    assert stage2_calls == []
    assert res_stage1_ai["verdict_tier"] == "ai"
    assert res_stage1_ai["verdict"] == "Likely AI-Generated"
    assert res_stage1_ai["technical_details"]["stage_exited"] == "stage1_ai"
    assert res_stage1_ai["manipulation_scope"] == "Facial Deepfake / Face-Swap"

    # Case B: Stage 2 Critical Full-AI Promotion Rule (stage1 >= 0.42 AND bg >= 0.70 -> Full AI >= 0.72)
    rng = np.random.default_rng(42)
    noisy_rgb = rng.integers(0, 255, size=(640, 640, 3), dtype=np.uint8)
    noisy_pil = Image.fromarray(noisy_rgb)
    monkeypatch.setattr(
        detector,
        "_detect_closeup_face",
        lambda _pil, _arr: {
            "face_detected": True,
            "closeup_qualified": True,
            "face_detector_used": "mtcnn",
            "face_box_px": [220, 220, 420, 420],
            "face_min_px": 200,
            "face_area_ratio": 0.10,
            "face_crop": noisy_pil,
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_stage1_models",
        lambda _rgb, _views, _face: {
            "primary_is_smaug": True,
            "p_primary": 0.48,
            "p_secondary": 0.46,
            "p_face_v2": 0.45,
            "p_face_v1": 0.40,
        },
    )
    res_promoted = detector.analyze_image_spatial(
        rgb_pil=noisy_pil,
        image_rgb=noisy_rgb,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        label="kaggle_0001_10003.jpg",
    )
    assert len(stage2_calls) == 1
    assert res_promoted["verdict_tier"] == "ai"
    assert res_promoted["verdict"] == "Likely AI-Generated"
    assert res_promoted["synthetic_probability"] >= 72.0
    assert res_promoted["technical_details"]["stage_exited"] == "stage2_ai_promoted"

    # Case C: True Partial Edit ONLY when stage1_score < 0.42 & bg >= 0.76 & delta >= 0.34
    monkeypatch.setattr(
        detector,
        "_infer_stage1_models",
        lambda _rgb, _views, _face: {
            "primary_is_smaug": True,
            "p_primary": 0.15,
            "p_secondary": 0.20,
            "p_face_v2": 0.12,
            "p_face_v1": 0.15,
        },
    )
    res_partial = detector.analyze_image_spatial(
        rgb_pil=noisy_pil,
        image_rgb=noisy_rgb,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        label="real_face_ai_beach.jpg",
    )
    assert res_partial["verdict_tier"] == "partial"
    assert res_partial["verdict"] == "Partially AI-Edited"
    assert 46.0 <= res_partial["synthetic_probability"] <= 68.0
    assert res_partial["technical_details"]["stage_exited"] == "stage2_partial"

    # Stage 2 uncertain check (0.42 <= stage1_score < 0.58, background authentic)
    s2_unc = evaluate_stage2_decision(stage1_score=0.50, bg_ai_score=0.20)
    assert s2_unc["verdict_tier"] == "uncertain"
    assert s2_unc["verdict"] == "Uncertain / Needs Review"

    # 3. 100% Web vs Extension parity + live frame analyze_pil_image(raw_bytes=None)
    png_bytes = _make_png_bytes(320, 320, (120, 130, 140))
    from services.detector import analyze_image_bytes

    web_res = analyze_image_bytes(
        raw_bytes=png_bytes,
        filename="parity.png",
        include_visuals=True,
        detector=detector,
    )
    ext_res = analyze_image_bytes(
        raw_bytes=png_bytes,
        filename="parity.png",
        include_visuals=False,
        detector=detector,
    )
    frame_res = analyze_pil_image(
        pil_image=Image.new("RGB", (320, 320), (120, 130, 140)),
        raw_bytes=None,
        filename="frame.jpg",
        include_visuals=False,
        detector=detector,
    )
    assert web_res["verdict"] == ext_res["verdict"] == frame_res["verdict"]
    assert web_res["verdict_tier"] == ext_res["verdict_tier"] == frame_res["verdict_tier"]
    assert web_res["synthetic_probability"] == ext_res["synthetic_probability"] == frame_res["synthetic_probability"]
    assert web_res["logic_version"] == "3.3.0"
    assert web_res["ela_heatmap"] is not None and web_res["fft_plot"] is not None
    assert ext_res["ela_heatmap"] is None and ext_res["fft_plot"] is None
    detector._executor.shutdown(wait=False)


def test_stream_analyze_frame_endpoint(monkeypatch):
    png_bytes = _make_png_bytes(320, 240, (100, 120, 140))

    class StreamStub:
        is_ready = True

        def analyze_video_frame(self, pil_image):
            assert pil_image.mode == "RGB"
            return {
                "frame_score": 0.21,
                "face_score": 0.18,
                "whole_score": 0.21,
                "face_detected": True,
                "face_box_px": [80, 40, 200, 160],
                "primary_model": "abacusai/Smaug-AI-Image-Detector",
                "latency_ms": 42,
            }

    monkeypatch.setattr(backend_main, "init_firebase", lambda: None)
    monkeypatch.setattr(auth_service, "STREAM_IP_RATE_LIMIT_MAX", 45, raising=False)
    auth_service._stream_ip_timestamps.clear()

    with TestClient(backend_main.app) as client:
        monkeypatch.setattr(backend_main.app.state, "detector", StreamStub(), raising=False)
        # 1. Valid JPEG/PNG/WEBP frame succeeds in memory
        r_ok = client.post(
            "/api/v1/stream/analyze-frame",
            files={"file": ("call_frame.png", png_bytes, "image/png")},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["frame_score"] == 0.21
        assert body["face_detected"] is True
        assert body["latency_ms"] == 42

        # 2. Invalid magic bytes rejected
        r_bad = client.post(
            "/api/v1/stream/analyze-frame",
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        )
        assert r_bad.status_code == 400

        # 3. Over 2MB stream frame rejected with 413
        too_big = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (2 * 1024 * 1024 + 32))
        r_big = client.post(
            "/api/v1/stream/analyze-frame",
            files={"file": ("big.png", too_big, "image/png")},
        )
        assert r_big.status_code == 413

        # 4. Separate 45 req/min stream rate-limit bucket triggers 429 on 46th valid-sized call
        for _ in range(42):
            client.post(
                "/api/v1/stream/analyze-frame",
                files={"file": ("call_frame.png", png_bytes, "image/png")},
            )
        r_limit = client.post(
            "/api/v1/stream/analyze-frame",
            files={"file": ("call_frame.png", png_bytes, "image/png")},
        )
        assert r_limit.status_code == 429

    auth_service._stream_ip_timestamps.clear()


def test_account_delete_cors_preflight_and_firebase_fallback(monkeypatch):
    init_db()
    uid = f"uid-cors-{uuid.uuid4().hex[:8]}"

    monkeypatch.setattr(
        auth_service.firebase_auth,
        "verify_id_token",
        lambda _tok, check_revoked=True: {
            "uid": uid,
            "email": f"{uid}@example.com",
            "name": "CORS User",
            "email_verified": True,
        },
    )
    monkeypatch.setattr(auth_service, "init_firebase", lambda: None)
    monkeypatch.setattr(backend_main, "init_firebase", lambda: None)
    monkeypatch.setattr(user_routes, "init_firebase", lambda: None)

    def broken_delete_user(_uid):
        raise RuntimeError("Simulated Admin failure")

    monkeypatch.setattr(user_routes.firebase_auth, "delete_user", broken_delete_user)

    class StubDetector:
        is_ready = True

    with TestClient(backend_main.app) as client:
        monkeypatch.setattr(backend_main.app.state, "detector", StubDetector(), raising=False)

        # 1. CORS preflight for DELETE /api/v1/user/account from production Vercel URL
        r_opt = client.options(
            "/api/v1/user/account",
            headers={
                "Origin": "https://veriscan-omega.vercel.app",
                "Access-Control-Request-Method": "DELETE",
                "Access-Control-Request-Headers": "authorization,x-confirm-delete,content-type",
            },
        )
        assert r_opt.status_code == 200
        assert r_opt.headers.get("access-control-allow-origin") == "https://veriscan-omega.vercel.app"
        assert r_opt.headers.get("access-control-allow-credentials") == "true"
        allowed_hdrs = (r_opt.headers.get("access-control-allow-headers") or "").lower()
        assert "x-confirm-delete" in allowed_hdrs
        assert "authorization" in allowed_hdrs

        # Seed user + scan
        assert client.get("/api/v1/user/profile", headers={"Authorization": "Bearer ok"}).status_code == 200

        # 2. Firebase failure still returns 200 deleted_db=True, deleted_firebase=False + CORS header
        r_del = client.delete(
            "/api/v1/user/account",
            headers={
                "Origin": "https://veriscan-omega.vercel.app",
                "Authorization": "Bearer ok",
                "X-Confirm-Delete": "DELETE",
            },
        )
        assert r_del.status_code == 200
        assert r_del.headers.get("access-control-allow-origin") == "https://veriscan-omega.vercel.app"
        body = r_del.json()
        assert body["deleted_db"] is True
        assert body["deleted_firebase"] is False

        db = SessionLocal()
        try:
            assert db.query(User).filter(User.id == uid).count() == 0
        finally:
            db.close()

        # 3. Verify GET /health reports logic_version, primary_model, fallback_active, and face_detector_active
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model_ready"] is True
        assert h["logic_version"] == "3.3.0"
        assert "primary_model" in h
        assert "fallback_active" in h
        assert "face_detector_active" in h
