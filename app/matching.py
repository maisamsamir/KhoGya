"""Filter -> rank -> top 3, and the match lifecycle (claim, confirm, handover)."""
import json
import logging
from datetime import timedelta

from sqlalchemy import select

from . import config, mailer
from .ai import embeddings, features, ranker
from .db import LogEntry, Match, Notification, Photo, Report, now, vec_to_bytes

log = logging.getLogger("khogya.matching")
ACTIVE = ("suggested", "claimed", "confirmed")


def index_report(report: Report, photo_blobs: list):
    """Compute and attach embeddings. photo_blobs: list of (bytes, content_type, storage_key)."""
    index_text(report)
    add_photos(report, photo_blobs)


def index_text(report: Report):
    report.text_emb = vec_to_bytes(embeddings.embed_text(report.text))
    report.clip_text_emb = vec_to_bytes(embeddings.embed_clip_text(f"{report.title}, {report.category}"))


def add_photos(report: Report, photo_blobs: list):
    if not photo_blobs:
        return
    with embeddings.holding_photo_model():
        for data, ctype, key in photo_blobs:
            report.photos.append(Photo(storage_key=key, content_type=ctype, emb=vec_to_bytes(embeddings.embed_image(data))))


def notify(db, user_id: int, text: str, link: str, email: str | None = None):
    db.add(Notification(user_id=user_id, text=text, link=link))
    if email:
        mailer.send(email, "Khogya: " + text, f"{text}\n\nOpen Khogya to see it privately: {config.SITE_URL}{link}\n")


def log_event(db, match: Match, actor_id, action: str, note: str = ""):
    db.add(LogEntry(match_id=match.id, actor_id=actor_id, action=action, note=note))


def rank_for_lost(db, lost: Report, pool: list | None = None) -> list:
    """All found reports that pass the filters, best first, as dicts."""
    if pool is None:
        pool = db.scalars(select(Report).where(
            Report.kind == "found", Report.status == "open", Report.user_id != lost.user_id)).all()
    L = features.item_from_report(lost)
    cands = []
    for fr in pool:
        F = features.item_from_report(fr)
        if features.passes_filters(L, F):
            cands.append((fr, F, features.compute(L, F)))
    scores = ranker.score_many([c[2] for c in cands])
    out = [
        {"found": fr, "score": s, "features": f, "reasons": features.reasons(f, L, F)}
        for (fr, F, f), s in zip(cands, scores)
    ]
    out.sort(key=lambda r: r["score"], reverse=True)
    return out


def _upsert_match(db, lost: Report, cand: dict) -> tuple[Match, bool]:
    m = db.scalars(select(Match).where(Match.lost_id == lost.id, Match.found_id == cand["found"].id)).first()
    created = m is None
    if created:
        m = Match(lost_id=lost.id, found_id=cand["found"].id, score=cand["score"], status="suggested")
        db.add(m)
    if m.status == "suggested":
        m.score = cand["score"]
        m.features_json = json.dumps(cand["features"])
        m.reasons_json = json.dumps(cand["reasons"])
    db.flush()
    if created:
        log_event(db, m, None, "suggested", f"match score {cand['score']:.0%}")
    return m, created


def refresh_lost(db, lost: Report) -> list:
    """Recompute the top-3 for a lost report and store them. Returns the stored matches."""
    # Items this owner already ruled out ("Not mine"), the finder declined, or that are already
    # being claimed/handed over don't take one of the 3 suggestion slots; the next best fills in.
    taken = set(db.scalars(select(Match.found_id).where(Match.lost_id == lost.id, Match.status != "suggested")).all())
    ranked = [c for c in rank_for_lost(db, lost)
              if c["found"].id not in taken and c["score"] >= config.MATCH_THRESHOLD][: config.TOP_K]
    keep = []
    for c in ranked:
        m, _ = _upsert_match(db, lost, c)
        keep.append(m.id)
    # drop stale suggestions that fell out of the top 3
    for m in db.scalars(select(Match).where(Match.lost_id == lost.id, Match.status == "suggested")).all():
        if m.id not in keep:
            db.delete(m)
    db.commit()
    return keep


def on_found_reported(db, found: Report) -> int:
    """Check a new found item against every open lost report; notify owners privately."""
    lost_reports = db.scalars(select(Report).where(
        Report.kind == "lost", Report.status == "open", Report.user_id != found.user_id)).all()
    notified = 0
    for lost in lost_reports:
        before = set(db.scalars(select(Match.found_id).where(Match.lost_id == lost.id)).all())
        refresh_lost(db, lost)
        after = db.scalars(select(Match).where(Match.lost_id == lost.id, Match.found_id == found.id)).first()
        if after and found.id not in before:
            notify(db, lost.user_id, f"Someone found an item that might be your \"{lost.title}\" ({after.score:.0%} match).",
                   f"/reports/{lost.id}", lost.user.email)
            notified += 1
    db.commit()
    return notified


def matches_for(db, report: Report) -> list:
    col = Match.lost_id if report.kind == "lost" else Match.found_id
    q = select(Match).where(col == report.id)
    if report.kind == "found":
        q = q.where(Match.status != "suggested")  # finders only see claims, never suggestions
    return sorted(db.scalars(q).all(), key=lambda m: (m.status not in ACTIVE, -m.score))


def close_other_matches(db, match: Match):
    for m in db.scalars(select(Match).where(
            ((Match.lost_id == match.lost_id) | (Match.found_id == match.found_id)) & (Match.id != match.id))).all():
        if m.status in ACTIVE:
            m.status = "closed"
            log_event(db, m, None, "closed", f"item handed over through match #{match.id}")


def stats(db) -> dict:
    rows = db.scalars(select(Report)).all()
    ms = db.scalars(select(Match)).all()
    return {
        "lost": sum(r.kind == "lost" for r in rows),
        "found": sum(r.kind == "found" for r in rows),
        "returned": sum(m.status == "handed_over" for m in ms),
        "ranker": ranker.model_info(),
        "now": now(),
    }


# ------------------------------------------------------------------ report status, to-dos, expiry
EXPIRE_DAYS = config.MAX_DAYS_BETWEEN


def _all_matches(db, r: Report) -> list:
    col = Match.lost_id if r.kind == "lost" else Match.found_id
    return db.scalars(select(Match).where(col == r.id)).all()


def status_line(db, r: Report) -> tuple[str, str]:
    """Plain-language status of a report, and a tone: action | wait | good | muted."""
    ms = _all_matches(db, r)
    done = next((m for m in ms if m.status == "handed_over"), None)
    if done:
        when = done.handover_at or done.updated_at
        verb = "Returned to you" if r.kind == "lost" else "Handed over"
        where = f" at {done.handover_place}" if done.handover_place else ""
        return f"{verb} on {when:%d %b}{where}", "good"
    if r.status == "withdrawn":
        return f"Closed on {(r.closed_at or r.created_at):%d %b}", "muted"
    if r.status == "expired":
        return f"Expired on {(r.closed_at or r.created_at):%d %b}", "muted"
    if r.status == "resolved":
        return "Resolved", "good"
    conf = next((m for m in ms if m.status == "confirmed"), None)
    if conf:
        mine = conf.owner_confirmed if r.kind == "lost" else conf.finder_confirmed
        other = conf.finder_confirmed if r.kind == "lost" else conf.owner_confirmed
        if other and not mine:
            return "Confirm the handover", "action"
        if mine:
            return "Waiting for the other person to confirm the handover", "wait"
        return "Contacts shared, arrange the handover", "action"
    claimed = [m for m in ms if m.status == "claimed"]
    if claimed:
        if r.kind == "found":
            return f"{len(claimed)} claim(s) to check", "action"
        return "Waiting for the finder to confirm", "wait"
    if r.kind == "lost":
        sug = [m for m in ms if m.status == "suggested"]
        if sug:
            best = max(m.score for m in sug)
            return f"{len(sug)} possible match{'es' if len(sug) > 1 else ''} (best {best:.0%})", "action"
        return "No confident match yet. We'll notify you", "wait"
    return "Waiting for the owner to report it", "wait"


def waiting_on_you(db, user) -> list:
    """Steps only this user can take, newest first: (text, link)."""
    out = []
    reports = db.scalars(select(Report).where(Report.user_id == user.id, Report.status == "open")
                         .order_by(Report.id.desc())).all()
    for r in reports:
        for m in _all_matches(db, r):
            role_owner = r.kind == "lost"
            if m.status == "suggested" and role_owner:
                out.append((f"Check a {m.score:.0%} match for your \"{r.title}\"", f"/matches/{m.id}"))
            elif m.status == "claimed" and not role_owner:
                out.append((f"Someone claims the \"{r.title}\" you found. Check their details", f"/matches/{m.id}"))
            elif m.status == "confirmed":
                mine = m.owner_confirmed if role_owner else m.finder_confirmed
                if not mine:
                    out.append((f"Confirm the handover of \"{m.lost.title}\"", f"/matches/{m.id}"))
    return out


def close_report(db, r: Report, status: str):
    r.status, r.closed_at = status, now()


def expire_old(db) -> int:
    """Close open reports older than EXPIRE_DAYS (unless a claim is in progress) and tell the owner."""
    cutoff = now() - timedelta(days=EXPIRE_DAYS)
    n = 0
    for r in db.scalars(select(Report).where(Report.status == "open")).all():
        if (r.renewed_at or r.created_at) > cutoff:
            continue
        ms = _all_matches(db, r)
        if any(m.status in ("claimed", "confirmed") for m in ms):
            continue
        close_report(db, r, "expired")
        for m in ms:
            if m.status == "suggested":
                m.status = "closed"
                log_event(db, m, None, "closed", "report expired")
        what = "still looking for" if r.kind == "lost" else "still holding"
        notify(db, r.user_id, f"Your report \"{r.title}\" expired after {EXPIRE_DAYS} days. Are you {what} it? You can keep it open.",
               f"/reports/{r.id}", r.user.email)
        n += 1
    if n:
        db.commit()
    return n
