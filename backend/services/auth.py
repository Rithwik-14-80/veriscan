"""Firebase Admin ID-token authentication, user upsert, and per-user scan rate limiting."""

import json
import logging
import os
from pathlib import Path
from threading import Lock
import time

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Request, status
import firebase_admin
from firebase_admin import auth as firebase_auth, credentials
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database import User, get_db

logger = logging.getLogger("veriscan.auth")

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

SCAN_RATE_LIMIT_MAX = 15
SCAN_RATE_LIMIT_LOCAL_MAX = int(os.getenv("SCAN_RATE_LIMIT_LOCAL_MAX", "200"))
EXTENSION_RATE_LIMIT_MAX = int(os.getenv("EXTENSION_RATE_LIMIT_MAX", "30"))
EXTENSION_RATE_LIMIT_LOCAL_MAX = int(os.getenv("EXTENSION_RATE_LIMIT_LOCAL_MAX", "200"))
BURST_IP_RATE_LIMIT_MAX = int(os.getenv("BURST_IP_RATE_LIMIT_MAX", "20"))
BURST_IP_RATE_LIMIT_WINDOW_SECONDS = 60.0
STREAM_IP_RATE_LIMIT_MAX = int(os.getenv("STREAM_IP_RATE_LIMIT_MAX", "45"))
STREAM_IP_RATE_LIMIT_WINDOW_SECONDS = 60.0
SCAN_RATE_LIMIT_WINDOW_SECONDS = 3600.0
_user_scan_timestamps: dict[str, list[float]] = {}
_ext_ip_timestamps: dict[str, list[float]] = {}
_burst_ip_timestamps: dict[str, list[float]] = {}
_stream_ip_timestamps: dict[str, list[float]] = {}
_scan_rate_lock = Lock()


def _resolve_service_account_path() -> Path:
    raw_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "").strip()
    if not raw_path:
        raise RuntimeError(
            "Server configuration error: FIREBASE_SERVICE_ACCOUNT_PATH must be set in backend/.env."
        )
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        backend_rel = (BACKEND_DIR / candidate).resolve()
        root_rel = (BACKEND_DIR.parent / candidate).resolve()
        candidate = backend_rel if backend_rel.exists() else root_rel
    if not candidate.is_file():
        raise RuntimeError("Firebase service account file could not be found at configured path.")
    return candidate


def init_firebase() -> None:
    """Initialize Firebase Admin SDK once at startup without logging credentials."""
    if firebase_admin._apps:
        return
    raw_sa_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
    if raw_sa_json:
        try:
            sa_info = json.loads(raw_sa_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Server configuration error: FIREBASE_SERVICE_ACCOUNT_JSON is not valid JSON."
            ) from exc
        if not isinstance(sa_info, dict):
            raise RuntimeError(
                "Server configuration error: FIREBASE_SERVICE_ACCOUNT_JSON must be a JSON object."
            )
        cred = credentials.Certificate(sa_info)
    else:
        sa_path = _resolve_service_account_path()
        cred = credentials.Certificate(str(sa_path))
    firebase_admin.initialize_app(cred)
    logger.info("Firebase Admin SDK initialized.")


def _is_local_dev_request(request: Request | None) -> bool:
    """Return True when running in local development (localhost/127.0.0.1 or ENV=development)."""
    env_mode = os.getenv("ENV", "").strip().lower()
    if env_mode in {"development", "dev", "local"}:
        return True
    if env_mode == "production":
        return False
    if request is None:
        return False
    if request.headers.get("x-forwarded-for") or request.headers.get("x-forwarded-host"):
        return False
    client_host = (request.client.host if request.client else "").strip().lower()
    host_header = request.headers.get("host", "").split(":")[0].strip().lower()
    local_hosts = {"127.0.0.1", "::1", "localhost"}
    return client_host in local_hosts and host_header in local_hosts


def check_scan_rate_limit(uid: str, request: Request | None = None) -> None:
    """Enforce per-user hourly scan limit (200/hr local dev, 15/hr production)."""
    max_scans = SCAN_RATE_LIMIT_LOCAL_MAX if _is_local_dev_request(request) else SCAN_RATE_LIMIT_MAX
    now = time.monotonic()
    cutoff = now - SCAN_RATE_LIMIT_WINDOW_SECONDS
    with _scan_rate_lock:
        recent = [ts for ts in _user_scan_timestamps.get(uid, []) if ts > cutoff]
        if len(recent) >= max_scans:
            _user_scan_timestamps[uid] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Scan rate limit exceeded ({max_scans} scans per hour). Please try again later.",
            )
        recent.append(now)
        _user_scan_timestamps[uid] = recent


def _extract_client_ip(request: Request) -> str:
    """Resolve caller IP safely from X-Forwarded-For (proxy) or socket client host."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host.strip()
    return "unknown"


def check_extension_ip_rate_limit(request: Request) -> None:
    """Enforce per-IP hourly limit for extension scans (200/hr local dev, 30/hr production)."""
    max_scans = (
        EXTENSION_RATE_LIMIT_LOCAL_MAX
        if _is_local_dev_request(request)
        else EXTENSION_RATE_LIMIT_MAX
    )
    client_ip = _extract_client_ip(request)
    now = time.monotonic()
    cutoff = now - SCAN_RATE_LIMIT_WINDOW_SECONDS
    with _scan_rate_lock:
        recent = [ts for ts in _ext_ip_timestamps.get(client_ip, []) if ts > cutoff]
        if len(recent) >= max_scans:
            _ext_ip_timestamps[client_ip] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Extension scan rate limit exceeded ({max_scans} scans per hour). Please try again later.",
            )
        recent.append(now)
        _ext_ip_timestamps[client_ip] = recent


def check_burst_ip_rate_limit(
    request: Request,
    max_requests: int = BURST_IP_RATE_LIMIT_MAX,
    window_seconds: float = BURST_IP_RATE_LIMIT_WINDOW_SECONDS,
) -> None:
    """Enforce per-IP sliding-window burst limit (20 requests/minute) to prevent compute abuse."""
    client_ip = _extract_client_ip(request)
    now = time.monotonic()
    cutoff = now - window_seconds
    with _scan_rate_lock:
        recent = [ts for ts in _burst_ip_timestamps.get(client_ip, []) if ts > cutoff]
        if len(recent) >= max_requests:
            _burst_ip_timestamps[client_ip] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many scan requests from this IP. Please wait a minute and try again.",
            )
        recent.append(now)
        _burst_ip_timestamps[client_ip] = recent


def check_stream_ip_rate_limit(
    request: Request,
    max_requests: int = STREAM_IP_RATE_LIMIT_MAX,
    window_seconds: float = STREAM_IP_RATE_LIMIT_WINDOW_SECONDS,
) -> None:
    """Enforce dedicated per-IP rate limit (45 requests/min) for live call frame analysis."""
    client_ip = _extract_client_ip(request)
    now = time.monotonic()
    cutoff = now - window_seconds
    with _scan_rate_lock:
        recent = [ts for ts in _stream_ip_timestamps.get(client_ip, []) if ts > cutoff]
        if len(recent) >= max_requests:
            _stream_ip_timestamps[client_ip] = recent
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Live stream frame rate limit reached. Slowing down requests.",
            )
        recent.append(now)
        _stream_ip_timestamps[client_ip] = recent


def clear_user_rate_limit(uid: str) -> None:
    """Remove cached in-memory scan rate-limit timestamps for a deleted user."""
    with _scan_rate_lock:
        _user_scan_timestamps.pop(uid, None)


def get_current_user_with_claims(
    request: Request,
    db: Session = Depends(get_db),
) -> tuple[User, dict]:
    """Verify Firebase Bearer ID token (including revocation & email_verified), upsert User, and return claims."""
    auth_header = request.headers.get("Authorization", "").strip()
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    token = auth_header[7:].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    if not firebase_admin._apps:
        init_firebase()

    try:
        decoded_token = firebase_auth.verify_id_token(token, check_revoked=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        ) from exc

    if decoded_token.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Email verification required. Please verify your email address.",
        )

    uid = decoded_token.get("uid") or decoded_token.get("sub")
    if not isinstance(uid, str) or not uid.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
        )

    email = (decoded_token.get("email") or "").strip().lower()
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated token does not contain an email address.",
        )

    display_name = (decoded_token.get("name") or "").strip()
    if not display_name:
        display_name = email.split("@")[0] or "VeriScan User"
    display_name = display_name[:120]

    user = db.query(User).filter(User.id == uid).first()
    if user is None:
        # Remove any stale non-matching UID record sharing the same email if one existed.
        stale_by_email = db.query(User).filter(User.email == email).first()
        if stale_by_email is not None:
            db.delete(stale_by_email)
            db.flush()

        user = User(id=uid, email=email, full_name=display_name)
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            user = db.query(User).filter(User.id == uid).first()
            if user is None:
                raise
        db.refresh(user)
    else:
        changed = False
        if user.email != email:
            user.email = email
            changed = True
        if display_name and user.full_name != display_name:
            user.full_name = display_name
            changed = True
        if changed:
            db.commit()
            db.refresh(user)

    return user, decoded_token


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Verify Firebase Bearer ID token (including revocation & email_verified) and upsert User."""
    user, _ = get_current_user_with_claims(request, db)
    return user
