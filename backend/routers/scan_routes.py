"""Private per-user scan history routes with strict anti-IDOR ownership checks."""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from database import ScanRecord, User, get_db
from services.auth import get_current_user

router = APIRouter(prefix="/api/scans", tags=["Scan History"])


class ScanRecordPublic(BaseModel):
    """Safe public scan summary (never exposes internal user_id or host paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    media_type: str
    verdict: str
    synthetic_probability: float
    manipulation_type: str
    sha256: str
    created_at: datetime


@router.get("", response_model=list[ScanRecordPublic])
def list_my_scans(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ScanRecordPublic]:
    """Return only the authenticated user's scan records, newest first."""
    records = (
        db.query(ScanRecord)
        .filter(ScanRecord.user_id == current_user.uid)
        .order_by(ScanRecord.created_at.desc())
        .all()
    )
    return [ScanRecordPublic.model_validate(rec) for rec in records]


@router.get("/{scan_id}", response_model=ScanRecordPublic)
def get_my_scan(
    scan_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ScanRecordPublic:
    """Return a single scan record only if owned by current_user; else 404 (anti-IDOR)."""
    record = (
        db.query(ScanRecord)
        .filter(ScanRecord.id == scan_id, ScanRecord.user_id == current_user.uid)
        .first()
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Record not found",
        )
    return ScanRecordPublic.model_validate(record)


@router.delete("/{scan_id}")
def delete_my_scan(
    scan_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Delete a scan record only if owned by current_user; else 404 (anti-IDOR)."""
    record = (
        db.query(ScanRecord)
        .filter(ScanRecord.id == scan_id, ScanRecord.user_id == current_user.uid)
        .first()
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Record not found",
        )
    db.delete(record)
    db.commit()
    return {"detail": "Record deleted."}
