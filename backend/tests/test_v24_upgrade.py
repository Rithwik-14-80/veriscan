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
from services.detector import DETECTOR_LOGIC_VERSION, DeepfakeDetector, compute_verdict_score  # noqa: E402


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


def test_detector_v30_ensemble_and_parity(monkeypatch):
    assert DETECTOR_LOGIC_VERSION == "3.0.0"
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    import threading

    # 1. Exact v3.0.0 mathematical formula verification
    score_auth, base_auth, verdict_auth, swap_auth = compute_verdict_score(
        p_model_a=0.10,
        p_model_b=0.20,
        p_b_deepfake=0.05,
        p_model_c_full=0.15,
        p_model_c_face=None,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=False,
    )
    assert abs(base_auth - 0.14) < 1e-4
    assert abs(score_auth - 0.14) < 1e-4
    assert verdict_auth == "Likely Authentic"
    assert swap_auth is False

    score_rev, _, verdict_rev, _ = compute_verdict_score(
        p_model_a=0.55,
        p_model_b=0.45,
        p_b_deepfake=0.10,
        p_model_c_full=0.40,
        p_model_c_face=None,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=False,
    )
    assert 0.40 <= score_rev < 0.65
    assert verdict_rev == "Uncertain / Needs Review"

    # Gentle OEM EXIF stabilizer reduces borderline score < 0.82 by 0.75
    score_exif, _, _, _ = compute_verdict_score(
        p_model_a=0.55,
        p_model_b=0.45,
        p_b_deepfake=0.10,
        p_model_c_full=0.40,
        p_model_c_face=None,
        raiw_detected=False,
        raiw_confidence=0.0,
        has_oem_exif=True,
    )
    assert abs(score_exif - round(score_rev * 0.75, 4)) < 1e-4

    # High-confidence RAIW bonus floors final score at 0.88
    score_raiw, _, verdict_raiw, _ = compute_verdict_score(
        p_model_a=0.30,
        p_model_b=0.25,
        p_b_deepfake=0.10,
        p_model_c_full=0.20,
        p_model_c_face=None,
        raiw_detected=True,
        raiw_confidence=0.90,
        has_oem_exif=False,
    )
    assert score_raiw >= 0.88
    assert verdict_raiw == "Likely AI-Generated"

    # 2. Mirror selfie with small face (80x80) skips face crop completely -> Authentic
    detector = DeepfakeDetector.__new__(DeepfakeDetector)
    detector.device = "cpu"
    detector._executor = ThreadPoolExecutor(max_workers=2)
    detector._bytes_cache = OrderedDict()
    detector._cache_lock = threading.Lock()

    rgb_img = np.full((1000, 1000, 3), 180, dtype=np.uint8)
    pil_img = Image.fromarray(rgb_img)

    monkeypatch.setattr(
        detector,
        "_detect_closeup_face",
        lambda _pil, _np_img: {
            "face_detected": True,
            "closeup_qualified": False,
            "face_box_px": [460, 200, 540, 280],
            "face_min_px": 80,
            "face_area_ratio": 0.0064,
            "face_crop": None,
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_raiw",
        lambda _pil: {"detected": False, "confidence": 0.0, "label": "unknown", "prob": 0.0},
    )

    seen_face_crops = []

    def fake_infer_mirror(_views, face_crop):
        seen_face_crops.append(face_crop)
        return {
            "p_model_a": 0.18,
            "p_model_b": 0.22,
            "p_b_deepfake": 0.06,
            "p_model_c_full": 0.25,
            "p_model_c_face": None,
        }

    monkeypatch.setattr(detector, "_infer_models", fake_infer_mirror)

    res_mirror = detector.analyze_image_spatial(
        rgb_pil=pil_img,
        image_rgb=rgb_img,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        label="mirror.jpg",
    )
    assert seen_face_crops == [None]
    assert res_mirror["verdict"] == "Likely Authentic"
    assert res_mirror["synthetic_probability"] < 40.0
    assert res_mirror["technical_details"]["model_c_face_crop"] == "skipped (small/no close-up face)"
    assert res_mirror["technical_details"]["logic_version"] == "3.0.0"

    # 3. Large close-up deepfake (>= 160px & >= 9% area) runs face crop & flags Likely AI-Generated
    monkeypatch.setattr(
        detector,
        "_detect_closeup_face",
        lambda _pil, _np_img: {
            "face_detected": True,
            "closeup_qualified": True,
            "face_box_px": [250, 150, 470, 370],
            "face_min_px": 220,
            "face_area_ratio": 0.18,
            "face_crop": pil_img,
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_models",
        lambda _views, face_crop: {
            "p_model_a": 0.28,
            "p_model_b": 0.55,
            "p_b_deepfake": 0.48,
            "p_model_c_full": 0.35,
            "p_model_c_face": 0.92 if face_crop is not None else None,
        },
    )
    res_fake = detector.analyze_image_spatial(
        rgb_pil=pil_img,
        image_rgb=rgb_img,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"camera_fields_present": []}},
        label="closeup_fake.jpg",
    )
    assert res_fake["verdict"] == "Likely AI-Generated"
    assert res_fake["synthetic_probability"] >= 65.0
    assert res_fake["technical_details"]["model_c_face_crop"] == 0.92

    # 4. 100% Web vs Extension parity via analyze_image_bytes + (DETECTOR_LOGIC_VERSION, sha256, include_visuals)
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
    assert web_res["verdict"] == ext_res["verdict"]
    assert web_res["synthetic_probability"] == ext_res["synthetic_probability"]
    assert web_res["manipulation_scope"] == ext_res["manipulation_scope"]
    assert web_res["logic_version"] == "3.0.0"
    assert ext_res["logic_version"] == "3.0.0"
    assert web_res["ela_heatmap"] is not None
    assert web_res["fft_plot"] is not None
    assert ext_res["ela_heatmap"] is None
    assert ext_res["fft_plot"] is None
    detector._executor.shutdown(wait=False)
