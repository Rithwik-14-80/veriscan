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
from services.detector import DETECTOR_LOGIC_VERSION, DeepfakeDetector  # noqa: E402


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


def _region_stub(p_ai: float, p_df: float, p_vit_combined: float, p_vit_deepfake: float) -> dict:
    return {
        "p_ai": p_ai,
        "p_hum": round(100.0 - p_ai, 2),
        "p_df": p_df,
        "p_df_real": round(100.0 - p_df, 2),
        "p_vit_deepfake": p_vit_deepfake,
        "p_vit_combined": p_vit_combined,
        "p_vit_recentered": p_vit_combined,
        "raw_pos_probs": {
            "ai_vs_human": p_ai,
            "deepfake_v1": p_df,
            "vit_combined": p_vit_combined,
        },
        "raw_label_probs": {
            "ai_vs_human": {"ai": p_ai, "human": round(100.0 - p_ai, 2)},
            "deepfake_v1": {"fake": p_df, "real": round(100.0 - p_df, 2)},
            "vit_multi": {
                "real": round(100.0 - p_vit_combined, 2),
                "artificial": round(max(0.0, p_vit_combined - p_vit_deepfake), 2),
                "deepfake": p_vit_deepfake,
            },
        },
        "fused": round(max(p_ai, p_df, p_vit_combined) * 0.6, 2),
        "weighted_raw": round((p_ai + p_df + p_vit_combined) / 3.0, 2),
        "agree_count": int(p_ai >= 50) + int(p_df >= 50) + int(p_vit_combined >= 50),
        "strong_agree_count": int(p_ai >= 65) + int(p_df >= 65) + int(p_vit_combined >= 65),
        "agreement_status": "stubbed",
        "laplacian_std": 55.0,
    }


def test_detector_v24_calibration_and_parity(monkeypatch):
    assert DETECTOR_LOGIC_VERSION == "2.4.0"
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor
    import threading

    detector = DeepfakeDetector.__new__(DeepfakeDetector)
    detector.device = "cpu"
    detector._executor = ThreadPoolExecutor(max_workers=2)
    detector._result_cache = OrderedDict()
    detector._bytes_cache = OrderedDict()
    detector._cache_lock = threading.Lock()

    # Scenario A: Mirror selfie with small distant face (80x80 inside 1000x1000) & flat background
    rgb_img = np.full((1000, 1000, 3), 180, dtype=np.uint8)
    pil_img = Image.fromarray(rgb_img)

    monkeypatch.setattr(
        detector,
        "_detect_face_regions",
        lambda _pil, _np_img: {
            "face_detected": True,
            "face_box": (460, 200, 540, 280),
            "face_box_px": [460, 200, 540, 280],
            "face_min_px": 80,
            "face_area_ratio": 0.0064,
            "face_lap_sharpness": 55.0,
            "is_small_or_distant_face": True,
            "face_weight": 0.5,
            "inner_face_roi_box": (456, 196, 544, 284),
            "face_roi_box": (442, 182, 558, 298),
            "inner_face_crop": pil_img,
            "boundary_face_crop": pil_img,
            "face_crop": pil_img,
            "bg_crops": {"top_left": pil_img},
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_raiw",
        lambda _pil: {
            "prob": 10.0,
            "detected": False,
            "label": "unknown",
            "subfamily": None,
            "confidence": 50.0,
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_regions_batched",
        lambda items, chunk_size=8, include_vit=True: [
            _region_stub(22.0, 24.0, 15.0, 7.0)
            if ":global" in tag
            else _region_stub(18.0, 96.0, 15.0, 7.0)
            for tag, _p, _v in items
        ],
    )
    monkeypatch.setattr(
        detector,
        "_infer_perimeter_zones_batched",
        lambda _pil, tag="image": {
            "center_subject": 20.0,
            "top_border": 0.0,
            "bottom_border": 0.0,
            "left_border": 0.0,
            "right_border": 0.0,
        },
    )

    res_mirror = detector.analyze_image_spatial(
        rgb_pil=pil_img,
        image_rgb=rgb_img,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"intact": False}},
        label="mirror.jpg",
    )
    assert res_mirror["verdict"] == "Authentic"
    assert res_mirror["synthetic_probability"] < 36.0
    assert res_mirror["technical_details"]["face_min_px"] == 80
    assert res_mirror["technical_details"]["face_weight"] == 0.5
    assert set(["top_border", "bottom_border", "left_border", "right_border"]).issubset(
        set(res_mirror["technical_details"]["ignored_low_texture_strips"])
    )

    # Scenario B: High-res close-up deepfake (face_min_px=220, dual agreement)
    monkeypatch.setattr(
        detector,
        "_detect_face_regions",
        lambda _pil, _np_img: {
            "face_detected": True,
            "face_box": (250, 150, 470, 370),
            "face_box_px": [250, 150, 470, 370],
            "face_min_px": 220,
            "face_area_ratio": 0.18,
            "face_lap_sharpness": 160.0,
            "is_small_or_distant_face": False,
            "face_weight": 1.0,
            "inner_face_roi_box": (239, 139, 481, 381),
            "face_roi_box": (201, 101, 518, 418),
            "inner_face_crop": pil_img,
            "boundary_face_crop": pil_img,
            "face_crop": pil_img,
            "bg_crops": {"top_left": pil_img},
        },
    )
    monkeypatch.setattr(
        detector,
        "_infer_regions_batched",
        lambda items, chunk_size=8, include_vit=True: [
            _region_stub(28.0, 35.0, 22.0, 12.0)
            if ":global" in tag
            else _region_stub(30.0, 92.0, 82.0, 72.0)
            for tag, _p, _v in items
        ],
    )
    res_fake = detector.analyze_image_spatial(
        rgb_pil=pil_img,
        image_rgb=rgb_img,
        provenance={"provenance_ai_detected": False, "oem_camera_exif": {"intact": False}},
        label="closeup_fake.jpg",
    )
    assert res_fake["synthetic_probability"] >= 72.0
    assert "Manipulated" in res_fake["verdict"]

    # Verify perimeter low-texture filtering directly on smooth wall image
    smooth_forensics = forensics.compute_perimeter_forensics(rgb_img)
    assert set(["top_border", "bottom_border", "left_border", "right_border"]).issubset(
        set(smooth_forensics["ignored_low_texture_strips"])
    )
    assert smooth_forensics["outpaint_seam_score"] == 0.0

    # Verify web vs extension parity via unified analyze_image_bytes helper
    png_bytes = _make_png_bytes(320, 320, (120, 130, 140))
    from services.detector import analyze_image_bytes

    class ParityStub:
        def __init__(self):
            self._bytes_cache = OrderedDict()
            self._cache_lock = threading.Lock()

        def analyze_image_spatial(self, rgb_pil, image_rgb, provenance, label="image"):
            return {
                "verdict": "Authentic",
                "synthetic_probability": 18.4,
                "manipulation_type": "None Detected",
                "manipulation_scope": "None Detected",
                "face_score": 16.0,
                "background_score": 12.0,
                "simple_checks": [],
                "forensic_summary": {
                    "headline": "Authentic",
                    "where_ai_included": "None",
                    "where_authentic": "Full frame",
                },
                "signal_breakdown": {"logic_version": DETECTOR_LOGIC_VERSION},
                "technical_details": {
                    "logic_version": DETECTOR_LOGIC_VERSION,
                    "backend_env": "local",
                    "face_min_px": 180,
                    "face_area_ratio": 0.25,
                    "face_weight": 1.0,
                    "ignored_low_texture_strips": ["top"],
                    "border_ela_delta": 1.25,
                },
            }

    parity_stub = ParityStub()
    web_res = analyze_image_bytes(
        raw_bytes=png_bytes,
        filename="parity.png",
        include_visuals=True,
        detector=parity_stub,
    )
    ext_res = analyze_image_bytes(
        raw_bytes=png_bytes,
        filename="parity.png",
        include_visuals=False,
        detector=parity_stub,
    )
    assert web_res["verdict"] == ext_res["verdict"]
    assert web_res["synthetic_probability"] == ext_res["synthetic_probability"]
    assert web_res["manipulation_type"] == ext_res["manipulation_type"]
    assert web_res["logic_version"] == DETECTOR_LOGIC_VERSION
    assert ext_res["logic_version"] == DETECTOR_LOGIC_VERSION
    assert web_res["heatmap_image"] is not None
    assert ext_res["heatmap_image"] is None
    assert len(parity_stub._bytes_cache) == 2
    detector._executor.shutdown(wait=False)
