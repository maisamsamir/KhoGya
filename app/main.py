"""Khogya web app: routes and pages."""
import io
import json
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
from sqlalchemy import func, select
from starlette.middleware.sessions import SessionMiddleware

from . import auth, config, locations, matching, storage
from .ai import embeddings
from .db import LogEntry, Match, Notification, Photo, Report, SessionLocal, User, init_db, now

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
    yield


app = FastAPI(title="Khogya", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware, secret_key=config.SECRET_KEY, session_cookie="khogya",
    same_site="none" if config.COOKIE_SECURE else "lax", https_only=config.COOKIE_SECURE,
    max_age=60 * 60 * 24 * 30,
)
app.mount("/static", StaticFiles(directory=config.BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=config.BASE_DIR / "templates")
templates.env.globals.update(
    describe_place=locations.describe, categories=config.CATEGORIES, zones=locations.zones,
    all_locations=locations.all_locations,
)
templates.env.filters["dt"] = lambda d: d.strftime("%d %b %Y, %I:%M %p").replace(" 0", " ") if d else ""
templates.env.filters["fromjson"] = json.loads


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class LoginRequired(Exception):
    pass


@app.exception_handler(LoginRequired)
async def _login_redirect(request: Request, exc):
    return RedirectResponse(f"/login?next={request.url.path}", status_code=303)


def user_required(request: Request, db=Depends(get_db)) -> User:
    u = auth.current_user(request, db)
    if not u:
        raise LoginRequired()
    return u


def csrf_token(request: Request) -> str:
    if "csrf" not in request.session:
        request.session["csrf"] = secrets.token_urlsafe(24)
    return request.session["csrf"]


async def check_csrf(request: Request):
    form = await request.form()
    if not secrets.compare_digest(str(form.get("csrf", "")), request.session.get("csrf", "-")):
        raise HTTPException(400, "Your session expired. Go back, reload the page and try again.")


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


@app.get("/", response_class=HTMLResponse)
def home(request: Request, db=Depends(get_db)):
    user = auth.current_user(request, db)
    ctx = {"stats": matching.stats(db)}
    if user:
        ctx["reports"] = db.scalars(select(Report).where(Report.user_id == user.id).order_by(Report.id.desc())).all()
        ctx["notes"] = db.scalars(select(Notification).where(Notification.user_id == user.id)
                                  .order_by(Notification.id.desc()).limit(5)).all()
    return render(request, "home.html", db, **ctx)


# ------------------------------------------------------------------ sign in
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: str = "/", db=Depends(get_db)):
    return render(request, "login.html", db, next=next if next.startswith("/") else "/",
                  domains=config.ALLOWED_EMAIL_DOMAINS)


@app.post("/login", dependencies=[Depends(check_csrf)])
def login_start(request: Request, email: str = Form(...), next: str = Form("/"), db=Depends(get_db)):
    email = email.strip().lower()
    if not auth.email_allowed(email):
        flash(request, "Please use your NUST email address (" + ", ".join("@" + d for d in config.ALLOWED_EMAIL_DOMAINS) + ").", "err")
        return back("/login")
    code = auth.start_login(db, email)
    if code is None:
        flash(request, "Too many codes requested. Wait 15 minutes and try again.", "err")
        return back("/login")
    request.session["pending_email"] = email
    request.session["next"] = next if next.startswith("/") else "/"
    if config.SHOW_DEV_CODE:
        flash(request, f"Dev mode: your code is {code}", "info")
    return back("/login/verify")


@app.get("/login/verify", response_class=HTMLResponse)
def verify_page(request: Request, db=Depends(get_db)):
    if "pending_email" not in request.session:
        return back("/login")
    return render(request, "verify.html", db, email=request.session["pending_email"])


@app.post("/login/verify", dependencies=[Depends(check_csrf)])
def verify(request: Request, code: str = Form(...), db=Depends(get_db)):
    email = request.session.get("pending_email")
    user = auth.verify_login(db, email, code) if email else None
    if not user:
        flash(request, "That code is wrong or expired.", "err")
        return back("/login/verify")
    nxt = request.session.pop("next", "/")
    request.session.pop("pending_email", None)
    request.session["uid"] = user.id
    if not user.phone:
        flash(request, "Signed in. Add a phone number or WhatsApp on your profile so a match can reach you.", "info")
    return back(nxt)


@app.post("/logout", dependencies=[Depends(check_csrf)])
def logout(request: Request):
    request.session.clear()
    return back("/")


@app.get("/profile", response_class=HTMLResponse)
def profile(request: Request, user=Depends(user_required), db=Depends(get_db)):
    return render(request, "profile.html", db)


@app.post("/profile", dependencies=[Depends(check_csrf)])
def profile_save(request: Request, name: str = Form(""), phone: str = Form(""), user=Depends(user_required), db=Depends(get_db)):
    user = db.get(User, user.id)
    user.name, user.phone = name.strip()[:120], phone.strip()[:40]
    db.commit()
    flash(request, "Profile saved.")
    return back("/profile")


# ------------------------------------------------------------------ reports
@app.get("/report/{kind}", response_class=HTMLResponse)
def report_form(kind: str, request: Request, user=Depends(user_required), db=Depends(get_db)):
    if kind not in ("lost", "found"):
        raise HTTPException(404)
    return render(request, "report_form.html", db, kind=kind, now=now())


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


@app.post("/report/{kind}")
async def report_submit(
    kind: str, request: Request,
    category: str = Form(...), title: str = Form(...), description: str = Form(""),
    loc_from: str = Form(""), loc_to: str = Form(""), place_note: str = Form(""),
    time_from: str = Form(...), time_to: str = Form(...), kept_at: str = Form(""),
    photos: list[UploadFile] = File(default=[]), csrf: str = Form(""),
    user=Depends(user_required), db=Depends(get_db),
):
    if kind not in ("lost", "found"):
        raise HTTPException(404)
    if not secrets.compare_digest(csrf, request.session.get("csrf", "-")):
        raise HTTPException(400, "Your session expired. Go back, reload the page and try again.")

    def fail(msg):
        flash(request, msg, "err")
        return back(f"/report/{kind}")

    if category not in config.CATEGORIES:
        return fail("Pick a category.")
    title = title.strip()[:120]
    if len(title) < 3:
        return fail("Give the item a short name, like \"black Casio calculator\".")
    try:
        t1, t2 = _parse_dt(time_from), _parse_dt(time_to)
    except ValueError:
        return fail("Enter the time window.")
    if t2 < t1:
        t1, t2 = t2, t1
    if t1 > now() + timedelta(minutes=10):
        return fail("The time can't be in the future.")
    t2 = min(t2, now())
    if t2 - t1 > timedelta(days=14):
        return fail("Keep the time window under 14 days.")
    lf = locations.get(loc_from) if loc_from else None
    lt = locations.get(loc_to) if loc_to else None
    if kind == "found" and not lf:
        return fail("Say where you found it.")
    if kind == "lost":
        today = db.scalar(select(func.count(Report.id)).where(
            Report.user_id == user.id, Report.kind == "lost", Report.created_at > now() - timedelta(days=1)))
        if today >= config.MAX_LOST_REPORTS_PER_DAY:
            return fail("You've reached today's limit of lost reports.")
    try:
        blobs = await _read_photos(photos)
    except ValueError as e:
        return fail(str(e))
    if kind == "found" and not blobs:
        return fail("Add at least one photo of the item you found. Only possible owners will ever see it.")

    r = Report(kind=kind, user_id=user.id, category=category, title=title,
               description=description.strip()[:1500], loc_from=lf.id if lf else None,
               loc_to=lt.id if (lt and lf and lt.id != lf.id) else None, place_note=place_note.strip()[:200],
               time_from=t1, time_to=t2, kept_at=kept_at.strip()[:200])
    stored = [(b, "image/jpeg", storage.save(b, "image/jpeg")) for b in blobs]
    matching.index_report(r, stored)
    db.add(r)
    db.commit()
    if kind == "lost":
        matching.refresh_lost(db, r)
        flash(request, "Report saved. Here are the closest matches.")
    else:
        n = matching.on_found_reported(db, r)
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
    return render(request, "report_detail.html", db, r=r, matches=ms, active=active,
                  threshold=config.MATCH_THRESHOLD)


@app.post("/reports/{rid}/refresh", dependencies=[Depends(check_csrf)])
def report_refresh(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    if r.kind == "lost" and r.status == "open":
        matching.refresh_lost(db, r)
        flash(request, "Matches checked again.")
    return back(f"/reports/{rid}")


@app.post("/reports/{rid}/withdraw", dependencies=[Depends(check_csrf)])
def report_withdraw(rid: int, request: Request, user=Depends(user_required), db=Depends(get_db)):
    r = _own_report(db, rid, user)
    r.status = "withdrawn"
    for m in db.scalars(select(Match).where((Match.lost_id == r.id) | (Match.found_id == r.id))).all():
        if m.status in matching.ACTIVE:
            m.status = "closed"
            matching.log_event(db, m, user.id, "closed", "report withdrawn")
    db.commit()
    flash(request, "Report closed.")
    return back("/")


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
    m.status = "rejected"
    matching.log_event(db, m, user.id, "rejected", "owner says it's not theirs")
    db.commit()
    flash(request, "Okay, we won't show that one again.")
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
    return back(f"/reports/{m.found_id}")


@app.post("/matches/{mid}/handover", dependencies=[Depends(check_csrf)])
def match_handover(mid: int, request: Request, place: str = Form(""), when: str = Form(""), note: str = Form(""),
                   user=Depends(user_required), db=Depends(get_db)):
    m, role = _match_for(db, mid, user)
    if m.status != "confirmed":
        raise HTTPException(400)
    if role == "owner":
        m.owner_confirmed = True
    else:
        m.finder_confirmed = True
    if place.strip():
        m.handover_place = place.strip()[:200]
    try:
        m.handover_at = _parse_dt(when) if when else (m.handover_at or now())
    except ValueError:
        m.handover_at = now()
    matching.log_event(db, m, user.id, "handover_" + role,
                       f"{role} confirmed handover at {m.handover_place or 'campus'} on {m.handover_at:%d %b %Y %H:%M}. {note.strip()[:300]}")
    other = m.found if role == "owner" else m.lost
    if m.owner_confirmed and m.finder_confirmed:
        m.status = "handed_over"
        m.lost.status = m.found.status = "resolved"
        matching.close_other_matches(db, m)
        matching.log_event(db, m, None, "handed_over", "both sides confirmed. Item returned.")
        matching.notify(db, other.user_id, f"Handover of \"{m.lost.title}\" is complete. Thank you!", f"/matches/{m.id}")
        flash(request, "Handover logged. Both reports are now closed. Thanks for using Khogya!")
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


@app.get("/api/locations")
def api_locations():
    return JSONResponse([{"id": l.id, "name": l.name, "aliases": list(l.aliases), "zone": locations.zones()[l.zone_id]}
                         for l in locations.all_locations()])


@app.get("/how-it-works", response_class=HTMLResponse)
def how(request: Request, db=Depends(get_db)):
    return render(request, "how.html", db, threshold=config.MATCH_THRESHOLD)


@app.get("/admin", response_class=HTMLResponse)
def admin(request: Request, user=Depends(user_required), db=Depends(get_db)):
    if not auth.is_admin(user):
        raise HTTPException(404)
    logs = db.scalars(select(LogEntry).order_by(LogEntry.id.desc()).limit(200)).all()
    ms = db.scalars(select(Match)).all()
    by_status = {}
    for m in ms:
        by_status[m.status] = by_status.get(m.status, 0) + 1
    return render(request, "admin.html", db, logs=logs, by_status=by_status, stats=matching.stats(db),
                  users=db.scalar(select(func.count(User.id))))
