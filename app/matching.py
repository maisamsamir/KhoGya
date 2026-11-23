"""Filter -> rank -> top 3, and the match lifecycle (claim, confirm, handover)."""
import json
import logging

from sqlalchemy import select

from . import config, mailer
from .ai import embeddings, features, ranker
from .db import LogEntry, Match, Notification, Photo, Report, now, vec_to_bytes

log = logging.getLogger("khogya.matching")
ACTIVE = ("suggested", "claimed", "confirmed")


def index_report(report: Report, photo_blobs: list):
    """Compute and attach embeddings. photo_blobs: list of (bytes, content_type, storage_key)."""
    report.text_emb = vec_to_bytes(embeddings.embed_text(report.text))
    report.clip_text_emb = vec_to_bytes(embeddings.embed_clip_text(f"{report.title}, {report.category}"))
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
    ranked = [c for c in rank_for_lost(db, lost)[: config.TOP_K] if c["score"] >= config.MATCH_THRESHOLD]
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
