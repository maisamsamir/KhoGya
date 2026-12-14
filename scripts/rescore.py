"""Show, and optionally store, the current matcher's scores for the app's open lost reports.

    python -m scripts.rescore --lost 23     # print one lost report's candidates and their "Why this match" rows
    python -m scripts.rescore               # print every open lost report's top candidates
    python -m scripts.rescore --apply       # also store the new scores (after a matcher change)

Runs against DATABASE_URL. Without --apply it only reads. With --apply, each open lost report's top-3
suggestions are recomputed the same way as when a report is saved (suggestions that fall under the
threshold are removed, new ones above it are added, nobody is notified), and matches already claimed
get their score and explanation updated. Confirmed and handed-over matches are left as they are.
"""
import argparse
import json

from sqlalchemy import select

from app import matching
from app.ai import colour, features
from app.db import Match, Report, SessionLocal


def show(db, lost):
    print(f"\nLost #{lost.id} {lost.title!r}  colours in text: {sorted(colour.colours_in(lost.text)) or '-'}")
    for c in matching.rank_for_lost(db, lost)[:5]:
        F, f = c["found"], c["features"]
        probs = colour.photo_probs(features.item_from_report(F).photo_embs, F.category)
        top = sorted(probs.items(), key=lambda t: -t[1])[:3] if probs else None
        print(f"  #{F.id:<3} {F.title[:28]:28s} {c['score']:5.0%}  photo colours: "
              + (", ".join(f"{k} {v:.0%}" for k, v in top) if top else "-"))
        for label, v, note in features.breakdown(f, c["reasons"]):
            print(f"        {label:12s} {'  -' if v is None else f'{v:4.0%}'}  {note}")


def apply(db):
    lost_reports = db.scalars(select(Report).where(Report.kind == "lost", Report.status == "open")).all()
    for lost in lost_reports:
        matching.refresh_lost(db, lost)
        ranked = {c["found"].id: c for c in matching.rank_for_lost(db, lost)}
        for m in db.scalars(select(Match).where(Match.lost_id == lost.id, Match.status == "claimed")).all():
            c = ranked.get(m.found_id)
            if c:
                m.score, m.features_json, m.reasons_json = c["score"], json.dumps(c["features"]), json.dumps(c["reasons"])
        db.commit()
    print(f"rescored {len(lost_reports)} open lost reports")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lost", type=int, help="only this lost report")
    ap.add_argument("--apply", action="store_true", help="store the new scores")
    a = ap.parse_args()
    with SessionLocal() as db:
        if a.lost:
            reports = [db.get(Report, a.lost)]
        else:
            reports = db.scalars(select(Report).where(Report.kind == "lost", Report.status == "open")).all()
        for r in reports:
            show(db, r)
        if a.apply:
            apply(db)


if __name__ == "__main__":
    main()
