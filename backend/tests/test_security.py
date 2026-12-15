"""Automated security, Firebase Auth, anti-IDOR, rate-limit, and secret audit suite."""

from pathlib import Path
import re
import sys
import uuid

from fastapi.testclient import TestClient
import pytest
import requests

BASE_URL = "http://127.0.0.1:8000"
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _resolve_sample_image() -> Path:
    candidates = [
        REPO_ROOT / "samples" / "real.jpg",
        REPO_ROOT / "sample" / "real.jpeg",
        REPO_ROOT / "real.jpeg",
    ]
    for path in candidates:
        if path.exists():
            return path
    pytest.fail(f"No sample real image found in {[str(c) for c in candidates]}")


def _resolve_sample_video() -> Path:
    candidates = [
        REPO_ROOT / "samples" / "test.mp4",
        REPO_ROOT / "test.mp4",
    ]
    for path in candidates:
        if path.exists():
            return path
    pytest.fail(f"No sample video found in {[str(c) for c in candidates]}")


def _new_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def _assert_no_sensitive_leaks(body_text: str) -> None:
    lowered = body_text.lower()
    assert "private_key" not in lowered
    assert "hashed_password" not in lowered
    assert "firebase-service-account" not in lowered
    assert "traceback" not in lowered
    assert not re.search(r"[a-zA-Z]:\\\\", body_text)
    assert not re.search(r"[a-zA-Z]:\\", body_text)


@pytest.fixture(scope="module")
def sample_image_path() -> Path:
    return _resolve_sample_image()


@pytest.fixture(scope="module")
def sample_video_path() -> Path:
    return _resolve_sample_video()


def test_live_health_and_unauthenticated_401(sample_image_path: Path, sample_video_path: Path):
    anon = _new_session()

    r_health = anon.get(f"{BASE_URL}/api/health", timeout=5)
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok", "model_ready": True}
    _assert_no_sensitive_leaks(r_health.text)

    assert anon.get(f"{BASE_URL}/api/auth/me", timeout=5).status_code == 401
    assert anon.get(f"{BASE_URL}/api/scans", timeout=5).status_code == 401
    assert anon.get(f"{BASE_URL}/api/scans/{uuid.uuid4()}", timeout=5).status_code == 401
    assert anon.delete(f"{BASE_URL}/api/scans/{uuid.uuid4()}", timeout=5).status_code == 401

    with sample_image_path.open("rb") as f:
        r_img = anon.post(
            f"{BASE_URL}/api/analyze-image",
            files={"file": (sample_image_path.name, f, "image/jpeg")},
            timeout=15,
        )
    assert r_img.status_code == 401

    with sample_video_path.open("rb") as f:
        r_vid = anon.post(
            f"{BASE_URL}/api/analyze-video",
            files={"file": (sample_video_path.name, f, "video/mp4")},
            timeout=15,
        )
    assert r_vid.status_code == 401

    # Invalid Bearer token must fail with 401
    r_bad = anon.get(
        f"{BASE_URL}/api/scans",
        headers={"Authorization": "Bearer forged.invalid.token"},
        timeout=5,
    )
    assert r_bad.status_code == 401


def test_firebase_auth_isolation_email_verified_and_rate_limit(monkeypatch, sample_image_path: Path):
    from database import ScanRecord, User, init_db
    import main as backend_main
    from services import auth as auth_service

    init_db()

    uid_a = f"fb-uid-a-{uuid.uuid4().hex[:8]}"
    uid_b = f"fb-uid-b-{uuid.uuid4().hex[:8]}"
    uid_unverified = f"fb-uid-unver-{uuid.uuid4().hex[:8]}"

    token_map = {
        "token-a": {
            "uid": uid_a,
            "email": f"alice.{uid_a}@example.com",
            "name": "Alice Firebase",
            "email_verified": True,
        },
        "token-b": {
            "uid": uid_b,
            "email": f"bob.{uid_b}@example.com",
            "name": "Bob Firebase",
            "email_verified": True,
        },
        "token-unverified": {
            "uid": uid_unverified,
            "email": f"unver.{uid_unverified}@example.com",
            "name": "Unverified User",
            "email_verified": False,
        },
    }

    def fake_verify_id_token(token: str, check_revoked: bool = True):
        assert check_revoked is True
        if token not in token_map:
            raise ValueError("Invalid token")
        return token_map[token]

    monkeypatch.setattr(auth_service.firebase_auth, "verify_id_token", fake_verify_id_token)
    monkeypatch.setattr(auth_service, "init_firebase", lambda: None)
    monkeypatch.setattr(backend_main, "init_firebase", lambda: None)

    class StubDetector:
        def analyze_image_spatial(self, rgb_pil, image_rgb, provenance, label="image"):
            return {
                "verdict": "Authentic",
                "synthetic_probability": 12.5,
                "manipulation_type": "None Detected",
                "signal_breakdown": {
                    "provenance_status": "No Manifest / Stripped",
                    "provenance_ai_detected": False,
                    "manipulation_type": "None Detected",
                    "face_synthetic_score": 1.0,
                    "background_synthetic_score": 12.5,
                    "global_synthetic_score": 12.5,
                    "ai_detector_score": 10.0,
                    "siglip_score": 5.0,
                },
            }

    with TestClient(backend_main.app) as client:
        backend_main.app.state.detector = StubDetector()

        # 1. Unverified email is blocked with HTTP 403
        r_unver = client.get("/api/auth/me", headers={"Authorization": "Bearer token-unverified"})
        assert r_unver.status_code == 403

        # 2. User A profile & scan
        r_me_a = client.get("/api/auth/me", headers={"Authorization": "Bearer token-a"})
        assert r_me_a.status_code == 200
        assert r_me_a.json()["id"] == uid_a
        _assert_no_sensitive_leaks(r_me_a.text)

        with sample_image_path.open("rb") as f:
            r_scan_a = client.post(
                "/api/analyze-image",
                headers={"Authorization": "Bearer token-a"},
                files={"file": (sample_image_path.name, f, "image/jpeg")},
            )
        assert r_scan_a.status_code == 200
        scan_id_a = r_scan_a.json()["scan_id"]

        # 3. User B sees 0 records, gets 404 on User A's scan_id, and forged user_id cannot spoof User A
        assert client.get("/api/scans", headers={"Authorization": "Bearer token-b"}).json() == []
        r_idor_get = client.get(f"/api/scans/{scan_id_a}", headers={"Authorization": "Bearer token-b"})
        assert r_idor_get.status_code == 404
        r_idor_del = client.delete(f"/api/scans/{scan_id_a}", headers={"Authorization": "Bearer token-b"})
        assert r_idor_del.status_code == 404

        with sample_image_path.open("rb") as f:
            r_forged = client.post(
                "/api/analyze-image",
                params={"user_id": uid_a},
                data={"user_id": uid_a},
                headers={"Authorization": "Bearer token-b"},
                files={"file": (sample_image_path.name, f, "image/jpeg")},
            )
        assert r_forged.status_code == 200
        scan_id_b = r_forged.json()["scan_id"]

        scans_a = client.get("/api/scans", headers={"Authorization": "Bearer token-a"}).json()
        scans_b = client.get("/api/scans", headers={"Authorization": "Bearer token-b"}).json()
        assert [s["id"] for s in scans_a] == [scan_id_a]
        assert [s["id"] for s in scans_b] == [scan_id_b]

        # 4. Per-user rate limit: 15 scans/hour -> 16th scan for User B returns 429
        for _ in range(14):
            with sample_image_path.open("rb") as f:
                r_ok = client.post(
                    "/api/analyze-image",
                    headers={"Authorization": "Bearer token-b"},
                    files={"file": (sample_image_path.name, f, "image/jpeg")},
                )
            assert r_ok.status_code == 200

        with sample_image_path.open("rb") as f:
            r_limit = client.post(
                "/api/analyze-image",
                headers={"Authorization": "Bearer token-b"},
                files={"file": (sample_image_path.name, f, "image/jpeg")},
            )
        assert r_limit.status_code == 429

        # Clean up synthetic test records & users from veriscan.db
        from database import SessionLocal

        db = SessionLocal()
        try:
            db.query(ScanRecord).filter(ScanRecord.user_id.in_([uid_a, uid_b])).delete(synchronize_session=False)
            db.query(User).filter(User.id.in_([uid_a, uid_b])).delete(synchronize_session=False)
            db.commit()
        finally:
            db.close()
        auth_service._user_scan_timestamps.pop(uid_a, None)
        auth_service._user_scan_timestamps.pop(uid_b, None)


def test_static_codebase_secret_and_gitignore_audit():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "backend/.env", "frontend/.env", "firebase-service-account.json", "*.db", "__pycache__/"):
        assert pattern in gitignore, f".gitignore missing ignore rule: {pattern}"

    sa_file = BACKEND_DIR / "firebase-service-account.json"
    assert sa_file.exists()
    sa_text = sa_file.read_text(encoding="utf-8")
    pk_match = re.search(r"-----BEGIN PRIVATE KEY-----\\n([A-Za-z0-9+/=\\n]{20,})", sa_text)
    private_key_snippet = pk_match.group(1)[:32] if pk_match else ""

    for py_file in BACKEND_DIR.rglob("*.py"):
        parts = set(py_file.parts)
        if "venv" in parts or "__pycache__" in parts or "tests" in parts:
            continue
        content = py_file.read_text(encoding="utf-8")
        assert "BEGIN PRIVATE KEY" not in content, f"Service account private key found in {py_file}"
        if private_key_snippet:
            assert private_key_snippet not in content

    main_src = (BACKEND_DIR / "main.py").read_text(encoding="utf-8")
    assert 'allow_origins=["*"]' not in main_src and "allow_origins=['*']" not in main_src

    frontend_src = FRONTEND_DIR / "src"
    for js_file in frontend_src.rglob("*"):
        if js_file.is_file() and js_file.suffix in {".js", ".jsx", ".ts", ".tsx"}:
            content = js_file.read_text(encoding="utf-8")
            assert "BEGIN PRIVATE KEY" not in content
            assert "localStorage" not in content, f"localStorage found in {js_file}"
            assert "sessionStorage" not in content, f"sessionStorage found in {js_file}"
            assert "console.log" not in content, f"console.log found in {js_file}"
