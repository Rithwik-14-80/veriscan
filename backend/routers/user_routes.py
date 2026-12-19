"""User profile and permanent account deletion routes strictly scoped to current_user."""

from datetime import datetime
import logging
from typing import Optional

from fastapi import APIRouter, Depends, Header, status
from fastapi.responses import JSONResponse
import firebase_admin
from firebase_admin import auth as firebase_auth
from pydantic import BaseModel
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from database import ScanRecord, User, get_db
from services.auth import (
    clear_user_rate_limit,
    get_current_user_with_claims,
    init_firebase,
)

logger = logging.getLogger("veriscan.user")

router = APIRouter(prefix="/api/v1/user", tags=["user"])


class UserProfileResponse(BaseModel):
    uid: str
    email: str
    display_name: str
    photo_url: Optional[str] = None
    created_at: datetime
    total_scans: int
    authentic_count: int
    ai_count: int
    last_scan_at: Optional[datetime] = None


class AccountDeleteResponse(BaseModel):
    detail: str
    deleted_db: bool
    deleted_firebase: bool


@router.get("/profile", response_model=UserProfileResponse)
def get_user_profile(
    auth_ctx: tuple[User, dict] = Depends(get_current_user_with_claims),
    db: Session = Depends(get_db),
) -> UserProfileResponse:
    """Return authenticated user's profile and live per-user scan statistics."""
    user, decoded_token = auth_ctx

    stats = (
        db.query(
            func.count(ScanRecord.id).label("total_scans"),
            func.coalesce(
                func.sum(
                    case((ScanRecord.verdict.in_(("Authentic", "Likely Authentic")), 1), else_=0)
                ),
                0,
            ).label("authentic_count"),
            func.coalesce(
                func.sum(
                    case((~ScanRecord.verdict.in_(("Authentic", "Likely Authentic")), 1), else_=0)
                ),
                0,
            ).label("ai_count"),
            func.max(ScanRecord.created_at).label("last_scan_at"),
        )
        .filter(ScanRecord.user_id == user.id)
        .one()
    )

    photo_raw = decoded_token.get("picture")
    photo_url = photo_raw.strip() if isinstance(photo_raw, str) and photo_raw.strip() else None

    return UserProfileResponse(
        uid=user.id,
        email=user.email,
        display_name=user.full_name,
        photo_url=photo_url,
        created_at=user.created_at,
        total_scans=int(stats.total_scans or 0),
        authentic_count=int(stats.authentic_count or 0),
        ai_count=int(stats.ai_count or 0),
        last_scan_at=stats.last_scan_at,
    )


@router.delete("/account", response_model=AccountDeleteResponse)
def delete_user_account(
    x_confirm_delete: Optional[str] = Header(default=None, alias="X-Confirm-Delete"),
    auth_ctx: tuple[User, dict] = Depends(get_current_user_with_claims),
    db: Session = Depends(get_db),
):
    """Permanently delete user's scan records, database profile, and Firebase Auth user."""
    if (x_confirm_delete or "").strip() != "DELETE":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": "Account deletion requires header X-Confirm-Delete: DELETE."},
        )

    user, _ = auth_ctx
    uid = user.id

    try:
        # Delete child scan_records rows before parent users row cleanly in one transaction.
        db.query(ScanRecord).filter(ScanRecord.user_id == uid).delete(synchronize_session=False)
        db.query(User).filter(User.id == uid).delete(synchronize_session=False)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Database deletion failed for authenticated account.")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Could not delete account records. Please try again later."},
        )

    clear_user_rate_limit(uid)

    deleted_firebase = False
    try:
        if not firebase_admin._apps:
            init_firebase()
        firebase_auth.delete_user(uid)
        deleted_firebase = True
    except firebase_auth.UserNotFoundError:
        deleted_firebase = False
    except Exception:
        # DB rows are already permanently wiped; return HTTP 200 so client SDK completes Firebase removal.
        logger.warning("Firebase Admin delete_user failed after DB cleanup; falling back to client deletion.")
        deleted_firebase = False

    return AccountDeleteResponse(
        detail="Account and all associated scan records permanently deleted.",
        deleted_db=True,
        deleted_firebase=deleted_firebase,
    )
