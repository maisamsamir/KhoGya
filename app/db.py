"""Database models. Works on SQLite (local) and Postgres (Supabase) through SQLAlchemy."""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import DATABASE_URL


TZ = ZoneInfo("Asia/Karachi")


def now():
    """Campus time (PKT). All times are stored as naive Pakistan time, which is what users type."""
    return datetime.now(TZ).replace(tzinfo=None, microsecond=0)


_kwargs = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    _kwargs["connect_args"] = {"check_same_thread": False}
else:
    # Supabase's pooler doesn't support prepared statements
    _kwargs.update(connect_args={"prepare_threshold": None}, pool_size=5, max_overflow=5, pool_recycle=300)
engine = create_engine(DATABASE_URL, **_kwargs)
if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def vec_to_bytes(v) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def bytes_to_vec(b) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    phone: Mapped[str] = mapped_column(String(40), default="")
    school: Mapped[str | None] = mapped_column(String(80), nullable=True)
    program: Mapped[str | None] = mapped_column(String(80), nullable=True)   # e.g. BSCS, BEE, MS DS
    batch: Mapped[str | None] = mapped_column(String(10), nullable=True)     # intake year, e.g. 2022
    cms_id: Mapped[str | None] = mapped_column(String(12), nullable=True, index=True)
    password_hash: Mapped[str | None] = mapped_column(String(200), nullable=True)
    failed_logins: Mapped[int | None] = mapped_column(Integer, nullable=True, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_login: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)

    @property
    def profile_complete(self) -> bool:
        basics = bool(self.name and self.phone and self.school and self.password_hash)
        if self.is_staff:
            return basics
        return basics and bool(self.program and self.batch and self.cms_id)

    @property
    def is_staff(self) -> bool:
        return self.school == "Staff / Faculty"


class LoginCode(Base):
    __tablename__ = "login_codes"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), index=True)
    code_hash: Mapped[str] = mapped_column(String(128))
    expires_at: Mapped[datetime] = mapped_column(DateTime)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    used: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(10), index=True)  # "lost" | "found"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    category: Mapped[str] = mapped_column(String(60), index=True)
    title: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    loc_from: Mapped[int | None] = mapped_column(Integer, nullable=True)
    loc_to: Mapped[int | None] = mapped_column(Integer, nullable=True)
    place_note: Mapped[str] = mapped_column(String(200), default="")
    time_from: Mapped[datetime] = mapped_column(DateTime)
    time_to: Mapped[datetime] = mapped_column(DateTime)
    # found only: where the item is now (e.g. "with me", "SEECS reception")
    kept_at: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)  # open | resolved | withdrawn | expired
    text_emb: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    clip_text_emb: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    # when the owner last said "keep it open" (expiry counts from here, else from created_at)
    renewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    user: Mapped[User] = relationship()
    photos: Mapped[list["Photo"]] = relationship(back_populates="report", cascade="all, delete-orphan", order_by="Photo.id")

    @property
    def text(self) -> str:
        return f"{self.category}. {self.title}. {self.description}".strip()


class Photo(Base):
    __tablename__ = "photos"
    id: Mapped[int] = mapped_column(primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    storage_key: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(60), default="image/jpeg")
    emb: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    report: Mapped[Report] = relationship(back_populates="photos")


class Match(Base):
    """A suggested pairing of a lost report with a found report.

    suggested -> claimed (owner says it's theirs) -> confirmed (finder agrees; contacts shared)
              -> handed_over (both sides confirm the handover)
    Either side can reject: rejected (owner says not mine) / declined (finder says not theirs).
    """
    __tablename__ = "matches"
    id: Mapped[int] = mapped_column(primary_key=True)
    lost_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    found_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    score: Mapped[float] = mapped_column(Float)
    features_json: Mapped[str] = mapped_column(Text, default="{}")
    reasons_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(20), default="suggested", index=True)
    claim_note: Mapped[str] = mapped_column(Text, default="")
    handover_place: Mapped[str] = mapped_column(String(200), default="")
    handover_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # optional messages each side shares once contacts are shared (e.g. "free after 3 pm, SEECS cafe")
    owner_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    finder_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    owner_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    finder_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=now, onupdate=now)

    lost: Mapped[Report] = relationship(foreign_keys=[lost_id])
    found: Mapped[Report] = relationship(foreign_keys=[found_id])


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    text: Mapped[str] = mapped_column(String(400))
    link: Mapped[str] = mapped_column(String(200), default="/")
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)


class SupportTicket(Base):
    __tablename__ = "support_tickets"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    email: Mapped[str] = mapped_column(String(200))
    topic: Mapped[str] = mapped_column(String(40))
    report_ref: Mapped[str] = mapped_column(String(40), default="")
    message: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)
    admin_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    user: Mapped["User | None"] = relationship()


class LogEntry(Base):
    """Append-only log of everything that happens to a match, including the handover."""
    __tablename__ = "match_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id", ondelete="CASCADE"), index=True)
    actor_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(40))
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=now)
    actor: Mapped[User | None] = relationship()


def init_db():
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns():
    """Tiny migration: add columns that newer versions of the models have (SQLite and Postgres)."""
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in have and col.nullable:
                ddl = col.type.compile(dialect=engine.dialect)
                with engine.begin() as conn:
                    conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN {col.name} {ddl}'))
