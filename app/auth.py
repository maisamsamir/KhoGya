"""Email sign-in with a 6-digit code, limited to NUST email domains."""
import hashlib
import hmac
import secrets
from datetime import timedelta

from fastapi import Request
from sqlalchemy import select

from . import config, mailer
from .db import LoginCode, User, now


def email_allowed(email: str) -> bool:
    email = (email or "").strip().lower()
    if email.count("@") != 1:
        return False
    local, domain = email.split("@")
    if not local or not domain:
        return False
    return any(domain == d or domain.endswith("." + d) for d in config.ALLOWED_EMAIL_DOMAINS)


def _hash(email: str, code: str) -> str:
    return hmac.new(config.SECRET_KEY.encode(), f"{email}:{code}".encode(), hashlib.sha256).hexdigest()


def start_login(db, email: str) -> str | None:
    """Create and send a code. Returns the code (callers only show it in dev mode)."""
    email = email.strip().lower()
    recent = db.scalars(select(LoginCode).where(
        LoginCode.email == email, LoginCode.created_at > now() - timedelta(minutes=15))).all()
    if len(recent) >= 5:
        return None
    code = f"{secrets.randbelow(10**6):06d}"
    db.add(LoginCode(email=email, code_hash=_hash(email, code),
                     expires_at=now() + timedelta(minutes=config.OTP_TTL_MINUTES)))
    db.commit()
    mailer.send(email, f"Your Khogya sign-in code: {code}",
                f"Your Khogya sign-in code is {code}.\nIt expires in {config.OTP_TTL_MINUTES} minutes.\n"
                "If you didn't ask for it, ignore this email.")
    return code


def verify_login(db, email: str, code: str) -> User | None:
    email = email.strip().lower()
    lc = db.scalars(select(LoginCode).where(LoginCode.email == email, LoginCode.used.is_(False))
                    .order_by(LoginCode.id.desc())).first()
    if not lc or lc.expires_at < now() or lc.attempts >= 5:
        return None
    lc.attempts += 1
    if not hmac.compare_digest(lc.code_hash, _hash(email, (code or "").strip())):
        db.commit()
        return None
    lc.used = True
    user = db.scalars(select(User).where(User.email == email)).first()
    if not user:
        user = User(email=email, name=email.split("@")[0].split(".")[0].title())
        db.add(user)
    db.commit()
    return user


def current_user(request: Request, db) -> User | None:
    uid = request.session.get("uid")
    return db.get(User, uid) if uid else None


def is_admin(user) -> bool:
    return bool(user and user.email in config.ADMIN_EMAILS)
