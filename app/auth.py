"""Email sign-in with a 6-digit code, limited to NUST email domains."""
import hashlib
import hmac
import re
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
        user = User(email=email, name="")
        db.add(user)
    user.failed_logins, user.locked_until, user.last_login = 0, None, now()
    db.commit()
    return user


def current_user(request: Request, db) -> User | None:
    uid = request.session.get("uid")
    return db.get(User, uid) if uid else None


def is_admin(user) -> bool:
    return bool(user and user.email in config.ADMIN_EMAILS)


# ------------------------------------------------------------------ passwords
_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)
MIN_PASSWORD = 8
MAX_FAILS = 3  # wrong passwords in a row before the account must sign in with an emailed code
NEEDS_CODE = "needs-code"


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${dk.hex()}"


def check_password(pw: str, stored: str | None) -> bool:
    if not stored or not stored.startswith("scrypt$"):
        return False
    _, salt, dk = stored.split("$")
    test = hashlib.scrypt((pw or "").encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    return hmac.compare_digest(test.hex(), dk)


def password_problem(pw: str, confirm: str) -> str | None:
    if len(pw or "") < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters for your password."
    if pw != confirm:
        return "The two passwords don't match."
    if pw.isdigit() or pw.lower() in {"password", "password1", "12345678", "khogya123"}:
        return "That password is too easy to guess. Mix letters and numbers."
    return None


def password_login(db, email: str, pw: str) -> tuple[User | None, str | None]:
    """Returns (user, error). After 3 wrong passwords in a row the password stops working until
    the person signs in with an emailed code (verify_login clears the count); error is NEEDS_CODE."""
    email = (email or "").strip().lower()
    user = db.scalars(select(User).where(User.email == email)).first()
    if not user or not user.password_hash:
        check_password(pw, hash_password("x"))  # same timing whether or not the account exists
        return None, "Wrong email or password. New here, or never set a password? Use \"Sign in with a code\"."
    if (user.failed_logins or 0) >= MAX_FAILS or (user.locked_until and user.locked_until > now()):
        check_password(pw, hash_password("x"))
        return None, NEEDS_CODE
    if not check_password(pw, user.password_hash):
        user.failed_logins = (user.failed_logins or 0) + 1
        db.commit()
        return None, NEEDS_CODE if user.failed_logins >= MAX_FAILS else "Wrong email or password."
    user.failed_logins, user.locked_until, user.last_login = 0, None, now()
    db.commit()
    return user, None


# ------------------------------------------------------------------ profile
_PHONE = re.compile(r"^\+?[0-9][0-9 \-]{8,16}[0-9]$")


def clean_phone(phone: str) -> str | None:
    """Accepts 03xx-xxxxxxx, +92 3xx xxxxxxx and similar. Returns a tidy version or None."""
    p = (phone or "").strip()
    if not _PHONE.match(p):
        return None
    digits = re.sub(r"\D", "", p)
    if not 10 <= len(digits) <= 15:
        return None
    return p
