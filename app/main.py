"""KhoGya web app: routes and pages."""
import io
import json
import re
import logging
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from sqlalchemy import delete, func, select
from starlette.middleware.sessions import SessionMiddleware

from . import auth, config, locations, mailer, matching, security, storage
from .ai import embeddings
from .db import LogEntry, Match, Notification, Photo, Report, SessionLocal, SupportTicket, User, init_db, now

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("khogya")


@asynccontextmanager
async def lifespan(app):
    init_db()
    try:
        storage.ensure_bucket()
    except Exception:
        log.exception("could not check the storage bucket")
    # Load the AI models in the background so the first report isn't slow
    threading.Thread(target=embeddings.warmup, daemon=True).start()
    threading.Thread(target=_expiry_loop, daemon=True).start()
    yield


def _expiry_loop():
    """Close reports older than 30 days, once at startup and then every hour."""
    import time
    while True:
        try:
            with SessionLocal() as db:
                n = matching.expire_old(db)
                if n:
                    log.info("expired %d old reports", n)
        except Exception:
            log.exception("expiry check failed")
        time.sleep(3600)


app = FastAPI(title="KhoGya", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware, secret_key=config.SECRET_KEY, session_cookie="khogya",
    same_site="lax", https_only=config.COOKIE_SECURE,
    max_age=60 * 60 * 24 * 30,
)
# Added last so it wraps everything: every response gets the security headers
app.add_middleware(security.SecurityHeadersMiddleware)
app.mount("/static", StaticFiles(directory=config.BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=config.BASE_DIR / "templates")
templates.env.globals.update(
    describe_place=locations.describe, categories=config.CATEGORIES, zones=locations.zones,
    contact_email=config.CONTACT_EMAIL,
    all_locations=locations.all_locations,
)
templates.env.filters["dt"] = lambda d: d.strftime("%d %b %Y, %I:%M %p").replace(" 0", " ") if d else ""
templates.env.filters["fromjson"] = json.loads


def _ago(d):
    """'just now', '12 min ago', '3 h ago', 'Yesterday', then the date."""
    if not d:
        return ""
    secs = (now() - d).total_seconds()
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    if secs < 2 * 86400:
        return "Yesterday"
    return d.strftime("%d %b").lstrip("0")


def _note_kind(text: str) -> str:
    """Pick an icon for a notification from its wording."""
    t = text.lower()
    if "might be your" in t:
        return "match"
    if "left you a note" in t:
        return "note"
    if "expired" in t:
        return "expire"
    if "isn't your" in t or "withdrawn" in t:
        return "nope"
    if "please confirm" in t or "thinks the" in t:
        return "action"
    return "done"


templates.env.filters["ago"] = _ago
templates.env.filters["note_kind"] = _note_kind
from .ai.features import breakdown as _breakdown  # noqa: E402
templates.env.filters["why"] = lambda m: _breakdown(json.loads(m.features_json or "{}"), json.loads(m.reasons_json or "[]"))
# 03001234567 -> 923001234567 for WhatsApp links
templates.env.filters["regex_pk"] = lambda d: ("92" + d[1:]) if d.startswith("0") else d


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class LoginRequired(Exception):
    pass


class ProfileRequired(Exception):
    pass


@app.exception_handler(LoginRequired)
async def _login_redirect(request: Request, exc):
    return RedirectResponse(f"/login?next={request.url.path}", status_code=303)


@app.exception_handler(ProfileRequired)
async def _profile_redirect(request: Request, exc):
    request.session["next"] = request.url.path
    return RedirectResponse("/welcome", status_code=303)


def user_required(request: Request, db=Depends(get_db)) -> User:
    u = auth.current_user(request, db)
    if not u:
        raise LoginRequired()
    if not u.profile_complete:
        raise ProfileRequired()
    return u


def csrf_token(request: Request) -> str:
    if "csrf" not in request.session:
        request.session["csrf"] = secrets.token_urlsafe(24)
    return request.session["csrf"]


async def check_csrf(request: Request):
    form = await request.form()
    if not secrets.compare_digest(str(form.get("csrf", "")), request.session.get("csrf", "-")):
        raise HTTPException(400, "Your session expired. Go back, reload the page and try again.")


async def login_guard(request: Request):
    """Sign-in forms: refuse an address that has failed too often, and count a bad or missing
    form token as a failed attempt (so scripted guessing without the form is limited too)."""
    ip = security.client_ip(request)
    wait = security.ip_limiter.retry_after(ip)
    if wait:
        raise security.TooManyAttempts(wait, request.url.path)
    try:
        await check_csrf(request)
    except HTTPException:
        security.ip_limiter.fail(ip)
        raise


@app.exception_handler(security.TooManyAttempts)
async def _too_many(request: Request, exc: security.TooManyAttempts):
    log.warning("sign-in throttled: %s %s for %ss", security.client_ip(request), exc.path, exc.retry_after)
    flash(request, f"Too many sign-in attempts. Try again in {security.wait_text(exc.retry_after)}, "
                   "or sign in with a code.", "err")
    with SessionLocal() as db:
        resp = render(request, "login.html", db, next="/", email="")
    resp.status_code = 429
    resp.headers["Retry-After"] = str(exc.retry_after)
    return resp


def flash(request: Request, msg: str, kind: str = "ok"):
    request.session.setdefault("flash", []).append([kind, msg])


def render(request: Request, name: str, db, **ctx):
    user = auth.current_user(request, db)
    unread = db.scalar(select(func.count(Notification.id)).where(
        Notification.user_id == user.id, Notification.read.is_(False))) if user else 0
    ctx.update(user=user, unread=unread, csrf=csrf_token(request), is_admin=auth.is_admin(user),
               flashes=request.session.pop("flash", []))
    return templates.TemplateResponse(request, name, ctx)


def back(url: str):
    return RedirectResponse(url, status_code=303)


# ------------------------------------------------------------------ pages
@app.get("/healthz")
def healthz():
    return {"ok": True}


TABS = {
    "lost": ("Lost", "Things you're still looking for"),
    "found": ("Found", "Things you found and are holding"),
    "retrieved": ("Retrieved", "Your lost items that came back to you"),
    "handed": ("Handed over", "Found items you returned to their owners"),
    "closed": ("Closed", "Reports you closed or that expired"),
}


def _tab_of(r: Report) -> str:
    if r.status == "open":
        return r.kind
    if r.status == "resolved":
        return "retrieved" if r.kind == "lost" else "handed"
    return "closed"


def _my_reports(db, user):
    rows = db.scalars(select(Report).where(Report.user_id == user.id).order_by(Report.id.desc())).all()
    groups = {k: [] for k in TABS}
    for r in rows:
        text, tone = matching.status_line(db, r)
        groups[_tab_of(r)].append({"r": r, "status": text, "tone": tone})
    return groups


@app.get("/", response_class=HTMLResponse)
def home(request: Request, db=Depends(get_db)):
    user = auth.current_user(request, db)
    if user and not user.profile_complete:
        return back("/welcome")
    ctx = {}
    if user:
        groups = _my_reports(db, user)
        ctx.update(groups=groups, tabs=TABS, todo=matching.waiting_on_you(db, user),
                   active=(groups["lost"] + groups["found"])[:4])
    return render(request, "home.html", db, **ctx)


@app.get("/my", response_class=HTMLResponse)
def my_reports(request: Request, tab: str = "lost", user=Depends(user_required), db=Depends(get_db)):
    if tab not in TABS:
        tab = "lost"
    return render(request, "my_reports.html", db, groups=_my_reports(db, user), tabs=TABS, tab=tab)


# ------------------------------------------------------------------ sign in
def _safe_next(n) -> str:
    n = str(n or "/")
    return n if n.startswith("/") and not n.startswith("//") else "/"


def _start_session(request: Request, user: User, nxt: str):
    request.session.pop("pending_email", None)
    request.session["uid"] = user.id
    if not user.profile_complete:
        request.session["next"] = nxt
        return back("/welcome")
    return back(nxt)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: str = "/", db=Depends(get_db)):
    return render(request, "login.html", db, next=_safe_next(next), email=request.session.pop("last_email", ""))


@app.post("/login", dependencies=[Depends(login_guard)])
def login_password(request: Request, email: str = Form(...), password: str = Form(""), next: str = Form("/"),
                   db=Depends(get_db)):
    email = email.strip().lower()[:200]
    account = "pw:" + email
    if security.account_limiter.retry_after(account):
        return _needs_code(request, db, email, next)
    user, err = auth.password_login(db, email, password)
    if err:
        security.ip_limiter.fail(security.client_ip(request))
        if security.account_limiter.fail(account):  # same for emails with and without an account
            err = auth.NEEDS_CODE
        if err == auth.NEEDS_CODE:
            return _needs_code(request, db, email, next)
        flash(request, err, "err")
        request.session["last_email"] = email
        return back(f"/login?next={_safe_next(next)}")
    security.account_limiter.success(account)
    return _start_session(request, user, _safe_next(next))


def _needs_code(request: Request, db, email: str, next: str):
    """After 3 wrong passwords: the password no longer works, so show the emailed-code sign-in
    (email filled in) with 429 so scripts can see they've been stopped."""
    flash(request, "Too many wrong passwords. For your safety, sign in with a code we email you. "
                   "You can set a new password afterwards in your profile.", "err")
    resp = render(request, "code_start.html", db, mode="code", next=_safe_next(next),
                  domains=config.ALLOWED_EMAIL_DOMAINS, email=email)
    resp.status_code = 429
    return resp


@app.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request, next: str = "/", db=Depends(get_db)):
    return render(request, "code_start.html", db, mode="signup", next=_safe_next(next),
                  domains=config.ALLOWED_EMAIL_DOMAINS, email=request.session.pop("last_email", ""))


@app.get("/login/code", response_class=HTMLResponse)
def code_page(request: Request, next: str = "/", db=Depends(get_db)):
    return render(request, "code_start.html", db, mode="code", next=_safe_next(next),
                  domains=config.ALLOWED_EMAIL_DOMAINS, email=request.session.pop("last_email", ""))


@app.post("/login/code", dependencies=[Depends(login_guard)])
def code_start(request: Request, email: str = Form(...), next: str = Form("/"), mode: str = Form("code"),
               db=Depends(get_db)):
    email = email.strip().lower()
    src = "/signup" if mode == "signup" else "/login/code"
    request.session["last_email"] = email[:200]
    if not auth.email_allowed(email):
        security.ip_limiter.fail(security.client_ip(request))
        flash(request, "Please use your NUST email address (" + ", ".join("@" + d for d in config.ALLOWED_EMAIL_DOMAINS) + ").", "err")
        return back(src)
    code = auth.start_login(db, email)
    if code is None:
        security.ip_limiter.fail(security.client_ip(request))
        flash(request, "Too many codes requested. Wait 15 minutes and try again.", "err")
        return back(src)
    request.session.pop("last_email", None)
    request.session["pending_email"] = email
    request.session["next"] = _safe_next(next)
    if config.SHOW_DEV_CODE:
        flash(request, f"Dev mode: your code is {code}", "info")
    return back("/login/verify")


@app.get("/login/verify", response_class=HTMLResponse)
def verify_page(request: Request, db=Depends(get_db)):
    if "pending_email" not in request.session:
        return back("/login")
    return render(request, "verify.html", db, email=request.session["pending_email"])


@app.post("/login/verify", dependencies=[Depends(login_guard)])
def verify(request: Request, code: str = Form(...), db=Depends(get_db)):
    email = request.session.get("pending_email")
    user = auth.verify_login(db, email, code) if email else None
    if not user:
        security.ip_limiter.fail(security.client_ip(request))
        flash(request, "That code is wrong or expired.", "err")
        return back("/login/verify")
    security.account_limiter.success("pw:" + user.email)  # the password works again
    return _start_session(request, user, _safe_next(request.session.pop("next", "/")))


@app.get("/welcome", response_class=HTMLResponse)
def welcome(request: Request, db=Depends(get_db)):
    user = auth.current_user(request, db)
    if not user:
        return back("/login")
    return _profile_page(request, db, "welcome.html", user)


def _split_name(full: str) -> tuple[str, str]:
    parts = (full or "").split()
    return (parts[0], " ".join(parts[1:])) if parts else ("", "")


def _profile_page(request, db, template, user, form=None, err=None):
    """Profile form. On a failed save it is shown again with what the person typed and the bad field marked."""
    first, last = _split_name(user.name)
    v = dict(first_name=first, surname=last, phone=user.phone or "", school=user.school or "",
             program=user.program or "", batch=user.batch or "", cms_id=user.cms_id or "", password="", password2="")
    if form is not None:
        v.update({k: form.get(k, "") for k in v})
    field, msg = err or ("", "")
    resp = render(request, template, db, schools=config.SCHOOLS, batches=config.BATCHES, min_pw=auth.MIN_PASSWORD,
                  v=v, err_field=field, err_msg=msg)
    if err:
        resp.status_code = 400
    return resp


def _save_profile(request, db, user, name, phone, school, password, password2, require_password,
                  program="", batch="", cms_id="", first_name="", surname=""):
    """Validates and saves profile fields. Returns (field, message) for the first problem, or None."""
    first, last = " ".join(first_name.split()), " ".join(surname.split())
    if first or last:
        if not first:
            return "first_name", "Enter your first name."
        if not last:
            return "surname", "Enter your surname."
        name = f"{first} {last}"
    name = " ".join(name.split())[:120]
    if len(name) < 2 or " " not in name:
        return "first_name", "Enter your first name and surname."
    tidy = auth.clean_phone(phone)
    if not tidy:
        return "phone", "Enter a valid phone number, like 0300 1234567."
    if school not in config.SCHOOLS:
        return "school", "Choose your school."
    staff = school == "Staff / Faculty"
    program = " ".join(program.split())[:80]
    cms_id = cms_id.strip()
    if not staff:
        if len(program) < 2:
            return "program", "Enter your degree programme / department, like BSCS or BEE."
        if batch not in config.BATCHES:
            return "batch", "Choose your batch (the year you joined NUST)."
        if not re.fullmatch(r"\d{5,7}", cms_id):
            return "cms_id", "Enter your CMS ID: the 5–7 digit number on your NUST student card."
        taken = db.scalar(select(func.count(User.id)).where(User.cms_id == cms_id, User.id != user.id))
        if taken:
            return "cms_id", "That CMS ID is already used by another account. If it's yours, contact the admins."
    if password or require_password:
        err = auth.password_problem(password, password2)
        if err:
            return ("password2" if "match" in err else "password"), err
    user.program = program or None
    user.batch = batch if batch in config.BATCHES else None
    user.cms_id = cms_id if re.fullmatch(r"\d{5,7}", cms_id) else None
    if password or require_password:
        user.password_hash = auth.hash_password(password)
    user.name, user.phone, user.school = name, tidy, school
    db.commit()
    return None


@app.post("/welcome", dependencies=[Depends(check_csrf)])
def welcome_save(request: Request, name: str = Form(""), first_name: str = Form(""), surname: str = Form(""), phone: str = Form(""), school: str = Form(""),
                 program: str = Form(""), batch: str = Form(""), cms_id: str = Form(""),
                 password: str = Form(""), password2: str = Form(""), db=Depends(get_db)):
    user = auth.current_user(request, db)
    if not user:
        return back("/login")
    err = _save_profile(request, db, user, name, phone, school, password, password2,
                        require_password=not user.password_hash, program=program, batch=batch, cms_id=cms_id,
                        first_name=first_name, surname=surname)
    if err:
        return _profile_page(request, db, "welcome.html", user, form=locals(), err=err)
    flash(request, "You're all set. Next time, sign in with your email and password.")
    return back(_safe_next(request.session.pop("next", "/")))


@app.get("/logout", response_class=HTMLResponse)
def logout_confirm(request: Request, db=Depends(get_db)):
    if not auth.current_user(request, db):
        return back("/")
    return render(request, "logout.html", db)


@app.post("/logout", dependencies=[Depends(check_csrf)])
def logout(request: Request):
    request.session.clear()
    request.session.setdefault("flash", []).append(["ok", "You've signed out."])
    return back("/")


@app.get("/profile", response_class=HTMLResponse)
def profile(request: Request, user=Depends(user_required), db=Depends(get_db)):
    return _profile_page(request, db, "profile.html", db.get(User, user.id))


@app.post("/profile", dependencies=[Depends(check_csrf)])
def profile_save(request: Request, name: str = Form(""), first_name: str = Form(""), surname: str = Form(""), phone: str = Form(""), school: str = Form(""),
                 program: str = Form(""), batch: str = Form(""), cms_id: str = Form(""),
                 password: str = Form(""), password2: str = Form(""), user=Depends(user_required), db=Depends(get_db)):
    user = db.get(User, user.id)
    err = _save_profile(request, db, user, name, phone, school, password, password2, require_password=False,
                        program=program, batch=batch, cms_id=cms_id, first_name=first_name, surname=surname)
    if err:
        return _profile_page(request, db, "profile.html", user, form=locals(), err=err)
    flash(request, "Profile and password saved." if password else "Profile saved.")
    return back("/profile")


# ------------------------------------------------------------------ reports
@app.get("/report/{kind}", response_class=HTMLResponse)
def report_form(kind: str, request: Request, user=Depends(user_required), db=Depends(get_db)):
    if kind not in ("lost", "found"):
        raise HTTPException(404)
    return _report_page(request, db, kind)


def _report_page(request, db, kind, r=None, form=None, err=None):
    """New/edit report form. After a rejected submit it is shown again with everything typed kept."""
    v = dict(category="", title="", description="", loc_from="", loc_to="", place_note="",
             time_from="", time_to="", kept_at="", _mode="one")
    if r:
        v.update(category=r.category, title=r.title, description=r.description or "", loc_from=r.loc_from or "",
                 loc_to=r.loc_to or "", place_note=r.place_note or "", kept_at=r.kept_at or "",
                 time_from=r.time_from.isoformat(timespec="minutes"), time_to=r.time_to.isoformat(timespec="minutes"),
                 _mode="route" if r.loc_to else "one")
    if form is not None:
        v.update({k: str(form.get(k) or "") for k in v if k != "_mode"})
        v["_mode"] = "route" if v["loc_to"] else "one"
    field, msg = err or ("", "")
    resp = render(request, "report_form.html", db, kind=kind, now=now(), r=r, v=v, err_field=field, err_msg=msg)
    if err:
        resp.status_code = 400
    return resp


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.strip()).replace(second=0, microsecond=0)


async def _read_photos(files: list[UploadFile]) -> list:
    out = []
    for f in (files or [])[: config.MAX_PHOTOS]:
        if not f or not f.filename:
            continue
        data = await f.read()
        if not data:
            continue
        if len(data) > config.MAX_PHOTO_BYTES:
            raise ValueError(f"{f.filename} is larger than 8 MB.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:
            raise ValueError(f"{f.filename} isn't an image we can read (use JPG or PNG).")
        # Re-encode: shrinks big phone photos and strips EXIF (including GPS)
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((1600, 1600))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        out.append(buf.getvalue())
    return out


def _validate(kind, category, title, time_from, time_to, loc_from, loc_to):
    """Shared checks for new and edited reports. Returns (values, error)."""
    if category not in config.CATEGORIES:
        return None, ("category", "Pick a category.")
    title = title.strip()[:120]
    if len(title) < 3:
        return None, ("title", "Give the item a short name, like \"black Casio calculator\".")
    try:
        t1, t2 = _parse_dt(time_from), _parse_dt(time_to)
    except ValueError:
        return None, ("time_from", "Enter the time window.")
    if t2 < t1:
        t1, t2 = t2, t1
    if t1 > now() + timedelta(minutes=10):
        return None, ("time_from", "The time can't be in the future.")
    t2 = min(t2, now())
    if t2 - t1 > timedelta(days=14):
        return None, ("time_from", "Keep the time window under 14 days.")
    lf = locations.get(loc_from) if loc_from else None
    lt = locations.get(loc_to) if loc_to else None
    if loc_from and not lf:
        return None, ("loc_from", "Pick a place from the list. Put extra detail in \"Exact spot\".")
    if loc_to and not lt:
        return None, ("loc_to", "Pick a place from the list. Put extra detail in \"Exact spot\".")
    if kind == "found" and not lf:
        return None, ("loc_from", "Say where you found it.")
    return dict(category=category, title=title, time_from=t1, time_to=t2,
                loc_from=lf.id if lf else None, loc_to=lt.id if (lt and lf and lt.id != lf.id) else None), None


def _rematch(db, r: Report) -> int:
    if r.status != "open":
        return 0
    if r.kind == "lost":
        matching.refresh_lost(db, r)
        return 0
    return matching.on_found_reported(db, r)


@app.post("/report/{kind}")
async def report_submit(
    kind: str, request: Request,
    category: str = Form(""), title: str = Form(""), description: str = Form(""),
    loc_from: str = Form(""), loc_to: str = Form(""), place_note: str = Form(""),
    time_from: str = Form(""), time_to: str = Form(""), kept_at: str = Form(""),
    photos: list[UploadFile] = File(default=[]), csrf: str = Form(""),
    user=Depends(user_required), db=Depends(get_db),
):
    if kind not in ("lost", "found"):
        raise HTTPException(404)
    if not secrets.compare_digest(csrf, request.session.get("csrf", "-")):
        raise HTTPException(400, "Your session expired. Go back, reload the page and try again.")

    form = dict(category=category, title=title, description=description, loc_from=loc_from, loc_to=loc_to,
                place_note=place_note, time_from=time_from, time_to=time_to, kept_at=kept_at)

    def fail(msg, field="photos"):
        err = msg if isinstance(msg, tuple) else (field, msg)
        return _report_page(request, db, kind, form=form, err=err)

    vals, err = _validate(kind, category, title, time_from, time_to, loc_from, loc_to)
    if err:
        return fail(err)
    if kind == "lost":
        today = db.scalar(select(func.count(Report.id)).where(
            Report.user_id == user.id, Report.kind == "lost", Report.created_at > now() - timedelta(days=1)))
        if today >= config.MAX_LOST_REPORTS_PER_DAY:
            return fail("You've reached today's limit of lost reports.", "")
    if kind == "found" and sum(1 for f in photos or [] if f and f.filename) > 1:
        return fail("A found item takes just one photo. Pick the clearest one.")
    try:
        blobs = await _read_photos(photos)
    except ValueError as e:
        return fail(str(e))
    if kind == "found" and not blobs:
        return fail("Add at least one photo of the item you found. Only possible owners will ever see it.")

    r = Report(kind=kind, user_id=user.id, description=description.strip()[:1500],
               place_note=place_note.strip()[:200], kept_at=kept_at.strip()[:200], **vals)
    stored = [(b, "image/jpeg", storage.save(b, "image/jpeg")) for b in blobs]
    matching.index_report(r, stored)
    db.add(r)
    db.commit()
    n = _rematch(db, r)
    if kind == "lost":
        flash(request, "Report saved. Here are the closest matches.")
    else:
        flash(request, "Thanks! The item is saved privately. "
              + (f"{n} possible owner(s) were notified." if n else "We'll notify the owner as soon as a matching lost report comes in."))
    return back(f"/reports/{r.id}")


def _own_report(db, rid: int, user) -> Report:
    r = db.get(Report, rid)
    if not r or r.user_id != user.id:
        raise HTTPException(404)
    return r


@app.get("/reports/{rid}", response_class=HTMLResponse)
def report_detail(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    ms = matching.matches_for(db, r)
    active = [m for m in ms if m.status in matching.ACTIVE + ("handed_over",)]
    status, tone = matching.status_line(db, r)
    editable = r.status == "open" and not any(m.status in ("claimed", "confirmed", "handed_over") for m in ms)
    return render(request, "report_detail.html", db, r=r, matches=ms, active=active, status=status, tone=tone,
                  editable=editable, threshold=config.MATCH_THRESHOLD)


@app.get("/reports/{rid}/edit", response_class=HTMLResponse)
def report_edit_page(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    if r.status != "open":
        flash(request, "Only open reports can be edited.", "err")
        return back(f"/reports/{rid}")
    return _report_page(request, db, r.kind, r=r)


@app.post("/reports/{rid}/edit")
async def report_edit(
    rid: int, request: Request,
    category: str = Form(""), title: str = Form(""), description: str = Form(""),
    loc_from: str = Form(""), loc_to: str = Form(""), place_note: str = Form(""),
    time_from: str = Form(""), time_to: str = Form(""), kept_at: str = Form(""),
    photos: list[UploadFile] = File(default=[]), remove_photo: list[int] = Form(default=[]), csrf: str = Form(""),
    user=Depends(user_required), db=Depends(get_db),
):
    if not secrets.compare_digest(csrf, request.session.get("csrf", "-")):
        raise HTTPException(400, "Your session expired. Go back, reload the page and try again.")
    r = _own_report(db, rid, user)
    if r.status != "open":
        raise HTTPException(400, "Only open reports can be edited.")

    form = dict(category=category, title=title, description=description, loc_from=loc_from, loc_to=loc_to,
                place_note=place_note, time_from=time_from, time_to=time_to, kept_at=kept_at)

    def fail(msg, field="photos"):
        err = msg if isinstance(msg, tuple) else (field, msg)
        return _report_page(request, db, r.kind, r=r, form=form, err=err)

    vals, err = _validate(r.kind, category, title, time_from, time_to, loc_from, loc_to)
    if err:
        return fail(err)
    keep = [p for p in r.photos if p.id not in set(remove_photo)]
    if r.kind == "found" and sum(1 for f in photos or [] if f and f.filename) > 1:
        return fail("A found item takes just one photo. Pick the clearest one.")
    try:
        blobs = await _read_photos(photos)
    except ValueError as e:
        return fail(str(e))
    if r.kind == "found" and blobs:
        keep = []  # found items have one photo: a new one replaces the old
    if len(keep) + len(blobs) > config.MAX_PHOTOS:
        return fail(f"Up to {config.MAX_PHOTOS} photos in total. Remove one first.")
    if r.kind == "found" and not keep and not blobs:
        return fail("A found report needs at least one photo.")
    for k, v in vals.items():
        setattr(r, k, v)
    r.description, r.place_note, r.kept_at = description.strip()[:1500], place_note.strip()[:200], kept_at.strip()[:200]
    for p in list(r.photos):
        if p not in keep:
            r.photos.remove(p)
    stored = [(b, "image/jpeg", storage.save(b, "image/jpeg")) for b in blobs]
    matching.index_text(r)
    matching.add_photos(r, stored)
    db.commit()
    n = _rematch(db, r)
    flash(request, "Report updated and matches recalculated." + (f" {n} possible owner(s) were notified." if n else ""))
    return back(f"/reports/{rid}")


@app.post("/reports/{rid}/refresh", dependencies=[Depends(check_csrf)])
def report_refresh(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    if r.kind == "lost" and r.status == "open":
        matching.refresh_lost(db, r)
        flash(request, "Matches checked again.")
    return back(f"/reports/{rid}")


@app.post("/reports/{rid}/renew", dependencies=[Depends(check_csrf)])
def report_renew(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    if r.status != "expired":
        raise HTTPException(400)
    r.status, r.closed_at, r.renewed_at = "open", None, now()
    db.commit()
    _rematch(db, r)
    flash(request, f"Your report is open again for another {matching.EXPIRE_DAYS} days.")
    return back(f"/reports/{rid}")


@app.get("/reports/{rid}/withdraw", response_class=HTMLResponse)
def report_withdraw_confirm(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    if r.status != "open":
        return back(f"/reports/{rid}")
    return render(request, "close_report.html", db, r=r)


@app.post("/reports/{rid}/withdraw", dependencies=[Depends(check_csrf)])
def report_withdraw(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    matching.close_report(db, r, "withdrawn")
    for m in db.scalars(select(Match).where((Match.lost_id == r.id) | (Match.found_id == r.id))).all():
        if m.status in matching.ACTIVE:
            m.status = "closed"
            matching.log_event(db, m, user.id, "closed", "report withdrawn")
    db.commit()
    flash(request, "Report closed. You can find it under My reports → Closed.")
    return back("/my")


# ------------------------------------------------------------------ matches
def _match_for(db, mid: int, user) -> tuple[Match, str]:
    m = db.get(Match, mid)
    if not m:
        raise HTTPException(404)
    if m.lost.user_id == user.id:
        return m, "owner"
    if m.found.user_id == user.id and m.status != "suggested":
        return m, "finder"
    raise HTTPException(404)


@app.get("/matches/{mid}", response_class=HTMLResponse)
def match_detail(mid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    logs = db.scalars(select(LogEntry).where(LogEntry.match_id == m.id).order_by(LogEntry.id)).all()
    return render(request, "match_detail.html", db, m=m, role=role, logs=logs,
                  now_iso=(now() + timedelta(minutes=10)).isoformat(timespec="minutes"),
                  contacts_shared=m.status in ("confirmed", "handed_over"))


@app.post("/matches/{mid}/claim", dependencies=[Depends(check_csrf)])
def match_claim(mid: int, request: Request, proof: str = Form(""), user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if role != "owner" or m.status != "suggested":
        raise HTTPException(400, "This match can't be claimed now.")
    if len(proof.strip()) < 5:
        flash(request, "Add a detail only the owner would know, so the finder can check it's yours.", "err")
        return back(f"/matches/{mid}")
    m.status, m.claim_note = "claimed", proof.strip()[:1000]
    matching.log_event(db, m, user.id, "claimed", "owner says this is their item")
    matching.notify(db, m.found.user_id, f"Someone thinks the \"{m.found.title}\" you found is theirs. Please check their details.",
                    f"/matches/{m.id}", m.found.user.email)
    db.commit()
    flash(request, "Sent to the finder privately. You'll get their contact once they confirm.")
    return back(f"/matches/{mid}")


@app.post("/matches/{mid}/reject", dependencies=[Depends(check_csrf)])
def match_reject(mid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if role != "owner" or m.status not in ("suggested", "claimed"):
        raise HTTPException(400)
    was_claimed = m.status == "claimed"
    m.status = "rejected"
    matching.log_event(db, m, user.id, "rejected", "owner says it's not theirs")
    if was_claimed:  # the finder was asked to check this claim; let them know it's withdrawn
        matching.notify(db, m.found.user_id, f"The claim on the \"{m.found.title}\" you found was withdrawn. We'll keep looking for its owner.",
                        f"/reports/{m.found_id}")
    db.commit()
    before = {x.found_id for x in matching.matches_for(db, m.lost) if x.status == "suggested"}
    matching.refresh_lost(db, m.lost)
    added = [x for x in matching.matches_for(db, m.lost) if x.status == "suggested" and x.found_id not in before]
    flash(request, "Got it, that item is removed from your matches."
          + (" Here's the next closest one." if len(added) == 1 else f" Here are {len(added)} more." if added
             else " There's no other confident match right now. We'll tell you when one comes in."))
    return back(f"/reports/{m.lost_id}")


@app.post("/matches/{mid}/confirm", dependencies=[Depends(check_csrf)])
def match_confirm(mid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if role != "finder" or m.status != "claimed":
        raise HTTPException(400)
    if db.scalar(select(func.count(Match.id)).where(Match.found_id == m.found_id, Match.status == "confirmed")):
        raise HTTPException(400, "You already confirmed another owner for this item.")
    m.status = "confirmed"
    matching.log_event(db, m, user.id, "confirmed", "finder confirmed; contacts shared")
    matching.notify(db, m.lost.user_id, f"The finder confirmed your \"{m.lost.title}\". Their contact is now visible.",
                    f"/matches/{m.id}", m.lost.user.email)
    matching.notify(db, m.found.user_id, f"Match confirmed: you're returning the \"{m.found.title}\" to its owner. "
                    "Their contact is now visible. Arrange the handover and log it.", f"/matches/{m.id}", m.found.user.email)
    db.commit()
    flash(request, "Confirmed. You can now see each other's contact details. Arrange the handover and log it here.")
    return back(f"/matches/{mid}")


@app.post("/matches/{mid}/decline", dependencies=[Depends(check_csrf)])
def match_decline(mid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if role != "finder" or m.status != "claimed":
        raise HTTPException(400)
    m.status = "declined"
    matching.log_event(db, m, user.id, "declined", "finder says the details don't match")
    matching.notify(db, m.lost.user_id, f"The finder said that item isn't your \"{m.lost.title}\". We'll keep looking.",
                    f"/reports/{m.lost_id}", m.lost.user.email)
    db.commit()
    matching.refresh_lost(db, m.lost)  # the owner gets the next best match in its place
    return back(f"/reports/{m.found_id}")


@app.post("/matches/{mid}/note", dependencies=[Depends(check_csrf)])
def match_note(mid: int, request: Request, note: str = Form(""), user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if m.status not in ("confirmed", "handed_over"):
        raise HTTPException(400, "You can add a note once contacts are shared.")
    note = note.strip()[:500]
    if role == "owner":
        m.owner_note = note or None
    else:
        m.finder_note = note or None
    if note:
        other = m.found if role == "owner" else m.lost
        matching.log_event(db, m, user.id, "note", note)
        matching.notify(db, other.user_id, f"{user.name} left you a note about \"{m.lost.title}\".", f"/matches/{m.id}")
    db.commit()
    flash(request, "Note saved. The other person can see it now." if note else "Note removed.")
    return back(f"/matches/{mid}")


@app.post("/matches/{mid}/handover", dependencies=[Depends(check_csrf)])
def match_handover(mid: int, request: Request, place: str = Form(""), when: str = Form(""), note: str = Form(""),
                   user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if m.status != "confirmed":
        raise HTTPException(400)
    when_at = None
    if when.strip():
        try:
            when_at = _parse_dt(when)
        except ValueError:
            when_at = None
        earliest = min(m.found.time_from, m.lost.time_from).replace(hour=0, minute=0)
        if when_at is None or when_at > now() + timedelta(minutes=10) or when_at < earliest:
            flash(request, f"Enter when the handover happened: between {earliest:%d %b} and now.", "err")
            return back(f"/matches/{mid}")
    if role == "owner":
        m.owner_confirmed = True
    else:
        m.finder_confirmed = True
    if place.strip():
        m.handover_place = place.strip()[:200]
    m.handover_at = when_at or m.handover_at or now()
    matching.log_event(db, m, user.id, "handover_" + role,
                       f"{role} confirmed handover at {m.handover_place or 'campus'} on {m.handover_at:%d %b %Y %H:%M}. {note.strip()[:300]}")
    other = m.found if role == "owner" else m.lost
    if m.owner_confirmed and m.finder_confirmed:
        m.status = "handed_over"
        matching.close_report(db, m.lost, "resolved")
        matching.close_report(db, m.found, "resolved")
        matching.close_other_matches(db, m)
        matching.log_event(db, m, None, "handed_over", "both sides confirmed. Item returned.")
        matching.notify(db, other.user_id, f"Handover of \"{m.lost.title}\" is complete. Thank you!", f"/matches/{m.id}")
        flash(request, "Handover logged. Both reports are now closed. Thanks for using KhoGya!")
    else:
        matching.notify(db, other.user_id, f"Please confirm the handover of \"{m.lost.title}\".", f"/matches/{m.id}",
                        other.user.email)
        flash(request, "Logged. Waiting for the other person to confirm the handover.")
    db.commit()
    return back(f"/matches/{mid}")


# ------------------------------------------------------------------ photos (never public)
@app.get("/photo/{pid}")
def photo(pid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    p = db.get(Photo, pid)
    if not p:
        raise HTTPException(404)
    r = p.report
    allowed = r.user_id == user.id
    if not allowed and r.kind == "found":
        # the owner of a lost report this item is matched to (top 3) may see it
        allowed = bool(db.scalar(select(func.count(Match.id)).join(Report, Match.lost_id == Report.id).where(
            Match.found_id == r.id, Report.user_id == user.id,
            Match.status.in_(matching.ACTIVE + ("handed_over",)))))
    if not allowed and r.kind == "lost":
        # a finder may see the owner's photos once the owner has claimed their item
        allowed = bool(db.scalar(select(func.count(Match.id)).join(Report, Match.found_id == Report.id).where(
            Match.lost_id == r.id, Report.user_id == user.id,
            Match.status.in_(("claimed", "confirmed", "handed_over")))))
    if not allowed:
        raise HTTPException(404)
    return Response(storage.load(p.storage_key), media_type=p.content_type,
                    headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------ notifications, places, admin
@app.get("/notifications", response_class=HTMLResponse)
def notifications(request: Request, user=Depends(user_required), db=Depends(get_db)):
    notes = db.scalars(select(Notification).where(Notification.user_id == user.id).order_by(Notification.id.desc()).limit(100)).all()
    resp = render(request, "notifications.html", db, notes=notes)
    for n in notes:
        n.read = True
    db.commit()
    return resp


@app.post("/notifications/clear", dependencies=[Depends(check_csrf)])
def notifications_clear(request: Request, user=Depends(user_required), db=Depends(get_db)):
    db.execute(delete(Notification).where(Notification.user_id == user.id))
    db.commit()
    flash(request, "Notifications cleared.")
    return back("/notifications")


@app.get("/api/locations")
def api_locations():
    return JSONResponse([{"id": l.id, "name": l.name, "aliases": list(l.aliases), "zone": locations.zones()[l.zone_id]}
                         for l in locations.all_locations()])


@app.get("/how-it-works")
def how():
    return back("/help#how")


def _help_page(request, db, form=None, err=None, sent=None):
    user = auth.current_user(request, db)
    v = dict(name=(user.name if user else ""), email=(user.email if user else ""), topic="", report_ref="", message="")
    if form:
        v.update({k: str(form.get(k) or "") for k in v})
    field, msg = err or ("", "")
    resp = render(request, "help.html", db, threshold=config.MATCH_THRESHOLD, topics=config.SUPPORT_TOPICS,
                  support_email=config.CONTACT_EMAIL, v=v, err_field=field, err_msg=msg, sent=sent,
                  expire_days=matching.EXPIRE_DAYS)
    if err:
        resp.status_code = 400
    return resp


@app.get("/help", response_class=HTMLResponse)
def help_page(request: Request, db=Depends(get_db)):
    sent = request.session.pop("support_sent", None)
    return _help_page(request, db, sent=sent)


@app.post("/help/contact", dependencies=[Depends(check_csrf)])
def help_contact(request: Request, name: str = Form(""), email: str = Form(""), topic: str = Form(""),
                 report_ref: str = Form(""), message: str = Form(""), website: str = Form(""), db=Depends(get_db)):
    if website:  # hidden field only bots fill in
        return back("/help")
    user = auth.current_user(request, db)
    form = dict(name=name, email=email, topic=topic, report_ref=report_ref, message=message)
    email = (user.email if user else email.strip().lower())[:200]
    if not user and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return _help_page(request, db, form, ("email", "Enter an email address we can reply to."))
    if topic not in config.SUPPORT_TOPICS:
        return _help_page(request, db, form, ("topic", "Choose what it's about."))
    message = message.strip()
    if len(message) < 10:
        return _help_page(request, db, form, ("message", "Tell us a little more (at least a sentence)."))
    recent = db.scalar(select(func.count(SupportTicket.id)).where(
        SupportTicket.email == email, SupportTicket.created_at > now() - timedelta(hours=1)))
    if recent >= 5:
        return _help_page(request, db, form, ("", "You've sent several requests in the last hour. We'll get back to you soon."))
    t = SupportTicket(user_id=user.id if user else None, name=(user.name if user else name.strip())[:120] or "",
                      email=email, topic=topic, report_ref=report_ref.strip().lstrip("#")[:40], message=message[:4000])
    db.add(t)
    db.commit()
    if config.SUPPORT_EMAIL:
        mailer.send(config.SUPPORT_EMAIL, f"[KhoGya support #{t.id}] {topic}",
                    f"From: {t.name or '-'} <{t.email}>\nReport #: {t.report_ref or '-'}\n\n{t.message}\n\n"
                    f"Open it in the admin console: /admin/support")
    request.session["support_sent"] = t.id
    return back("/help#contact")


# ------------------------------------------------------------------ admin console (separate layout)
def admin_required(request: Request, db=Depends(get_db)) -> User:
    u = user_required(request, db)
    if not auth.is_admin(u):
        raise HTTPException(404)
    return u


def render_admin(request, name, db, section, **ctx):
    ctx.update(section=section, open_support=db.scalar(
        select(func.count(SupportTicket.id)).where(SupportTicket.status == "open")))
    return render(request, name, db, **ctx)


@app.get("/admin", response_class=HTMLResponse)
def admin(request: Request, user=Depends(admin_required), db=Depends(get_db)):
    reports = db.scalars(select(Report)).all()
    ms = db.scalars(select(Match)).all()
    by_status = {}
    for m in ms:
        by_status[m.status] = by_status.get(m.status, 0) + 1

    today = now().date()
    days = [today - timedelta(days=i) for i in range(13, -1, -1)]
    per_day = [{"day": d, "lost": 0, "found": 0} for d in days]
    idx = {d: i for i, d in enumerate(days)}
    for r in reports:
        i = idx.get(r.created_at.date())
        if i is not None:
            per_day[i][r.kind] += 1
    peak = max([1] + [d["lost"] + d["found"] for d in per_day])

    done = [m for m in ms if m.status == "handed_over"]
    hours = []
    for m in done:
        end = db.scalar(select(LogEntry.created_at).where(LogEntry.match_id == m.id, LogEntry.action == "handed_over"))
        if end:
            hours.append((end - m.lost.created_at).total_seconds() / 3600)
    avg_h = sum(hours) / len(hours) if hours else None
    lost_total = sum(r.kind == "lost" for r in reports)
    recent = db.scalars(select(LogEntry).order_by(LogEntry.id.desc()).limit(8)).all()

    return render_admin(request, "admin/dashboard.html", db, "dashboard",
                        stats=matching.stats(db), users=db.scalar(select(func.count(User.id))),
                        per_day=per_day, peak=peak, returned=len(done), avg_h=avg_h, lost_total=lost_total,
                        matches_total=len(ms), by_status=by_status, recent=recent,
                        open_lost=sum(r.kind == "lost" and r.status == "open" for r in reports),
                        open_found=sum(r.kind == "found" and r.status == "open" for r in reports),
                        evaluation=_load_eval())


SEARCH_BY = {"any": "Anything", "id": "Report #", "email": "Email", "name": "Name", "cms": "CMS ID",
             "phone": "Phone", "item": "Item name / description"}


@app.get("/admin/reports", response_class=HTMLResponse)
def admin_reports(request: Request, kind: str = "", status: str = "", category: str = "", by: str = "any", q: str = "",
                  user=Depends(admin_required), db=Depends(get_db)):
    query = select(Report).join(User, Report.user_id == User.id).order_by(Report.id.desc())
    if kind in ("lost", "found"):
        query = query.where(Report.kind == kind)
    if status in ("open", "resolved", "withdrawn", "expired"):
        query = query.where(Report.status == status)
    if category in config.CATEGORIES:
        query = query.where(Report.category == category)
    by = by if by in SEARCH_BY else "any"
    t = q.strip()
    error = ""
    if t:
        like = f"%{t.lower()}%"
        digits = re.sub(r"\D", "", t)
        item = func.lower(Report.title).like(like) | func.lower(Report.description).like(like)
        if by == "id":
            if t.lstrip("#").strip().isdigit():
                query = query.where(Report.id == int(t.lstrip("#").strip()))
            else:
                error, query = "Report # must be a number, like 42 or #42.", query.where(Report.id == -1)
        elif by == "email":
            query = query.where(func.lower(User.email).like(like))
        elif by == "name":
            query = query.where(func.lower(User.name).like(like))
        elif by == "cms":
            query = query.where(User.cms_id.like(f"%{t}%"))
        elif by == "phone":
            query = query.where(func.replace(func.replace(func.replace(User.phone, " ", ""), "-", ""), "+", "")
                                .like(f"%{digits[-10:] or t}%"))
        elif by == "item":
            query = query.where(item)
        else:
            conds = item | func.lower(User.email).like(like) | func.lower(User.name).like(like)
            if t.lstrip("#").isdigit():
                conds = conds | (Report.id == int(t.lstrip("#"))) | User.cms_id.like(f"%{t}%")
            query = query.where(conds)
    rows = db.scalars(query.limit(500)).all()
    return render_admin(request, "admin/reports.html", db, "reports", rows=rows, kind=kind, status=status,
                        category=category, by=by, q=q, search_by=SEARCH_BY, error=error)


@app.get("/admin/reports/{rid}", response_class=HTMLResponse)
def admin_report(rid: int, request: Request, user=Depends(admin_required), db=Depends(get_db)):
    r = db.get(Report, rid)
    if not r:
        raise HTTPException(404)
    col = Match.lost_id if r.kind == "lost" else Match.found_id
    ms = db.scalars(select(Match).where(col == r.id).order_by(Match.score.desc())).all()
    logs = db.scalars(select(LogEntry).where(LogEntry.match_id.in_([m.id for m in ms] or [-1]))
                      .order_by(LogEntry.id)).all()
    reasons = {m.id: json.loads(m.reasons_json or "[]") for m in ms}
    others = db.scalar(select(func.count(Report.id)).where(Report.user_id == r.user_id, Report.id != r.id))
    status, tone = matching.status_line(db, r)
    expires = (r.renewed_at or r.created_at) + timedelta(days=matching.EXPIRE_DAYS) if r.status == "open" else None
    return render_admin(request, "admin/report.html", db, "reports", r=r, matches=ms, logs=logs, reasons=reasons,
                        others=others, status_text=status, expires=expires)


@app.get("/admin/users", response_class=HTMLResponse)
def admin_users(request: Request, user=Depends(admin_required), db=Depends(get_db)):
    users = db.scalars(select(User).order_by(User.id.desc())).all()
    counts = {}
    for uid, kind in db.execute(select(Report.user_id, Report.kind)).all():
        c = counts.setdefault(uid, {"lost": 0, "found": 0})
        c[kind] += 1
    return render_admin(request, "admin/users.html", db, "users", users=users, counts=counts)


@app.get("/admin/support", response_class=HTMLResponse)
def admin_support(request: Request, status: str = "open", user=Depends(admin_required), db=Depends(get_db)):
    q = select(SupportTicket).order_by(SupportTicket.id.desc())
    if status in ("open", "resolved"):
        q = q.where(SupportTicket.status == status)
    tickets = db.scalars(q.limit(300)).all()
    counts = dict(db.execute(select(SupportTicket.status, func.count(SupportTicket.id)).group_by(SupportTicket.status)).all())
    return render_admin(request, "admin/support.html", db, "support", tickets=tickets, status=status, counts=counts)


@app.post("/admin/support/{tid}", dependencies=[Depends(check_csrf)])
def admin_support_update(tid: int, request: Request, status: str = Form(""), admin_note: str = Form(""),
                         user=Depends(admin_required), db=Depends(get_db)):
    t = db.get(SupportTicket, tid)
    if not t:
        raise HTTPException(404)
    t.admin_note = admin_note.strip()[:2000]
    if status in ("open", "resolved") and status != t.status:
        t.status = status
        t.resolved_at = now() if status == "resolved" else None
    db.commit()
    flash(request, f"Request #{t.id} saved.")
    return back("/admin/support")


@app.get("/admin/log", response_class=HTMLResponse)
def admin_log(request: Request, user=Depends(admin_required), db=Depends(get_db)):
    logs = db.scalars(select(LogEntry).order_by(LogEntry.id.desc()).limit(300)).all()
    return render_admin(request, "admin/log.html", db, "log", logs=logs)


@app.get("/admin/photo/{pid}")
def admin_photo(pid: int, request: Request, user=Depends(admin_required), db=Depends(get_db)):
    p = db.get(Photo, pid)
    if not p:
        raise HTTPException(404)
    return Response(storage.load(p.storage_key), media_type=p.content_type, headers={"Cache-Control": "private, max-age=3600"})


def _load_eval():
    """Latest evaluation results: the live app's confirmed items, else the team's test objects, else the demo sample.
    Shows how often the right item comes first, for keyword search vs KhoGya, plus the safety margin."""
    for name, label in (("live", "real items from the app"), ("real", "your test objects"), ("sample", "demo sample")):
        f = config.ROOT_DIR / "eval" / name / "results.json"
        if not f.exists():
            continue
        try:
            data = json.loads(f.read_text())
            res = data["results"]
        except Exception:
            continue
        base = res.get("Keyword search (baseline)")
        ours = next((v for k, v in res.items() if "shown to users" in k), None)
        if not base or not ours:
            continue
        margin = next((v.get("margin_avg") for k, v in data.get("context_sweep", {}).items()
                       if abs(float(k) - config.CONTEXT_WEIGHT) < 1e-9), None)
        return {"label": label, "n": ours["lost_with_match"], "margin": margin,
                "no_match": (ours.get("no_match_correct"), ours.get("lost_without_match")),
                "rows": [{"name": "Keyword search", "top1": base["top1"], "top3": base["top3"], "base": True},
                         {"name": "KhoGya", "top1": ours["top1"], "top3": ours["top3"], "base": False}]}
    return None
