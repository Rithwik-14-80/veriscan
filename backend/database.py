"""SQLAlchemy database configuration (Neon PostgreSQL with SQLite fallback) and ORM models."""

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import uuid

from dotenv import load_dotenv
from sqlalchemy import DateTime, Float, ForeignKey, String, create_engine, inspect
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

logger = logging.getLogger("veriscan.database")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

DEFAULT_SQLITE_URL = f"sqlite:///{(BASE_DIR / 'veriscan.db').as_posix()}"


def _resolve_database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return DEFAULT_SQLITE_URL
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://"):
        # SQLAlchemy 2.1+ defaults postgresql:// to psycopg (v3); fall back to psycopg2 when only psycopg2-binary is installed.
        try:
            import psycopg  # noqa: F401
        except ImportError:
            raw = "postgresql+psycopg2://" + raw[len("postgresql://") :]
    return raw


DATABASE_URL = _resolve_database_url()
IS_SQLITE = DATABASE_URL.startswith("sqlite")

if IS_SQLITE:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=300,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base ORM class."""


class User(Base):
    """Authenticated user keyed strictly by immutable Firebase UID."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    scans: Mapped[list["ScanRecord"]] = relationship(
        "ScanRecord",
        back_populates="user",
        cascade="all, delete-orphan",
    )

    @property
    def uid(self) -> str:
        """Alias for immutable Firebase UID primary key."""
        return self.id


class ScanRecord(Base):
    """Persisted media analysis summary tied to an authenticated Firebase user."""

    __tablename__ = "scan_records"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    user_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    media_type: Mapped[str] = mapped_column(String(20), nullable=False)
    verdict: Mapped[str] = mapped_column(String(120), nullable=False)
    synthetic_probability: Mapped[float] = mapped_column(Float, nullable=False)
    manipulation_type: Mapped[str] = mapped_column(String(160), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    user: Mapped["User"] = relationship("User", back_populates="scans")


def init_db() -> None:
    """Create database tables safely (and migrate legacy local SQLite schemas if present)."""
    inspector = inspect(engine)
    if IS_SQLITE and inspector.has_table("users"):
        existing_cols = {col["name"] for col in inspector.get_columns("users")}
        if "hashed_password" in existing_cols:
            logger.info("Migrating legacy local-auth SQLite tables to Firebase UID schema.")
            Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    logger.info(
        "Database schema initialized (%s).",
        "SQLite" if IS_SQLITE else "PostgreSQL",
    )


def get_db():
    """Yield a SQLAlchemy database session per request."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
