"""Authenticated user profile route backed by Firebase ID tokens."""

from datetime import datetime

from fastapi import APIRouter, Depends
from firebase_admin import auth as firebase_auth
from pydantic import BaseModel, ConfigDict, EmailStr

from database import User
from services.auth import get_current_user

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


class UserPublic(BaseModel):
    """Strictly filtered public user representation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    full_name: str
    email: EmailStr
    created_at: datetime


@router.get("/me", response_model=UserPublic)
def get_me(current_user: User = Depends(get_current_user)) -> UserPublic:
    """Return the authenticated and email-verified user's public profile."""
    return UserPublic.model_validate(current_user)


@router.post("/logout")
def logout(current_user: User = Depends(get_current_user)) -> dict[str, str]:
    """Revoke Firebase refresh tokens for the authenticated user on sign-out."""
    try:
        firebase_auth.revoke_refresh_tokens(current_user.uid)
    except Exception:
        pass
    return {"detail": "Session revoked."}
