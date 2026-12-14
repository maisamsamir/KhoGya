"""Loads an evaluation dataset folder and builds labelled (lost, found) pairs.

Folder layout (see eval/README.md):
    reports.xlsx  the team's filled-in template (or reports.csv), one row per report
    photos/       image files named in the photos column
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from app import config, locations
from app.ai import embeddings, features


def parse_place(text):
    text = (text or "").strip()
    if not text:
        return None, None
    for sep in (" to ", "->", "→", " - "):
        if sep in text:
            a, b = [s.strip() for s in text.split(sep, 1)]
            la, lb = locations.find(a), locations.find(b)
            if not la or not lb:
                raise ValueError(f"unknown place in route: {text!r}")
            return la.id, lb.id
    l = locations.find(text)
    if not l:
        raise ValueError(f"unknown place: {text!r}")
    return l.id, None


DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def _dt(v):
    if isinstance(v, datetime):
        return v.replace(second=0, microsecond=0)
    s = str(v or "").strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return datetime.fromisoformat(s)


def read_rows(folder) -> list:
    """Rows from reports.xlsx (the team's template) or reports.csv, as dicts with a 'row' number.
    Rows with no title and no description are skipped (unused template rows)."""
    folder = Path(folder)
    xlsx, csv_path = folder / "reports.xlsx", folder / "reports.csv"
    rows = []
    if xlsx.exists():
        from openpyxl import load_workbook
        ws = load_workbook(xlsx, data_only=True)["Reports"]
        head = [str(c.value or "").strip() for c in ws[1]]
        for r, cells in enumerate(ws.iter_rows(min_row=3, values_only=True), 3):
            row = {h: (v if v is not None else "") for h, v in zip(head, cells) if h}
            row["row"] = r
            rows.append(row)
    elif csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8-sig") as fh:
            for r, row in enumerate(csv.DictReader(fh), 2):
                row["row"] = r
                rows.append(row)
    else:
        raise SystemExit(f"No reports.xlsx or reports.csv in {folder}")
    out = []
    for row in rows:
        row = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        if not row.get("title") and not row.get("description"):
            continue
        row["kind"] = str(row.get("kind", "")).lower()
        row["object_id"] = str(row.get("object_id", "")).strip()
        row["id"] = str(row.get("id") or f"{row['object_id']}-{row['kind'][:1].upper()}")
        if row.get("to_place"):
            row["place"] = f"{row.get('place', '')} to {row['to_place']}"
        out.append(row)
    return out


def _photo_path(folder: Path, name: str):
    p = folder / "photos" / name
    if p.exists():
        return p
    stem = Path(name).stem.lower()
    for q in (folder / "photos").glob("*"):
        if q.stem.lower() == stem and q.suffix.lower() in IMAGE_EXT:
            return q
    return None


def check(folder) -> tuple[list, list]:
    """(problems, warnings) as readable strings. Problems stop the scripts; warnings don't."""
    folder = Path(folder)
    problems, warnings, seen = [], [], {}
    rows = read_rows(folder)
    for row in rows:
        where = f"row {row['row']} ({row['object_id']} {row['kind']})"
        if row["kind"] not in ("lost", "found"):
            problems.append(f"{where}: kind must be lost or found")
            continue
        if not row["object_id"]:
            problems.append(f"{where}: object_id is empty")
        if (row["object_id"], row["kind"]) in seen:
            problems.append(f"{where}: {row['object_id']} has two {row['kind']} rows")
        seen[(row["object_id"], row["kind"])] = row
        if row.get("category") not in config.CATEGORIES:
            problems.append(f"{where}: category {row.get('category')!r} isn't one of the app's categories")
        if not row.get("title"):
            problems.append(f"{where}: title is empty")
        try:
            lf, _ = parse_place(row.get("place"))
            if row["kind"] == "found" and not lf:
                problems.append(f"{where}: found rows need a place")
        except ValueError as e:
            problems.append(f"{where}: {e}")
        try:
            t1, t2 = _dt(row.get("time_from")), _dt(row.get("time_to"))
            if t2 < t1:
                problems.append(f"{where}: time_to is before time_from")
        except (ValueError, TypeError):
            problems.append(f"{where}: times must look like 2026-11-30 09:00")
        names = [n.strip() for n in str(row.get("photos") or "").replace(",", ";").split(";") if n.strip()]
        if row["kind"] == "found" and len(names) > 1:
            problems.append(f"{where}: found rows take exactly one photo (like the app)")
        elif row["kind"] == "found" and not names:
            warnings.append(f"{where}: no photo (the app requires one for found items)")
        if len(names) > 3:
            problems.append(f"{where}: at most 3 photos")
        for n in names:
            if not _photo_path(folder, n):
                problems.append(f"{where}: photo {n!r} isn't in the photos folder")
    for (oid, kind), row in seen.items():
        other = seen.get((oid, "found" if kind == "lost" else "lost"))
        if other and row.get("written_by") and row.get("written_by") == other.get("written_by"):
            problems.append(f"{oid}: lost and found rows were written by the same person ({row['written_by']})")
        if kind == "lost" and other:
            try:
                if _dt(other["time_to"]) < _dt(row["time_from"]):
                    problems.append(f"{oid}: found before it was lost (found {other['time_to']}, lost from {row['time_from']})")
            except (ValueError, TypeError):
                pass
    return problems, warnings


def summary(folder) -> str:
    rows = read_rows(folder)
    lost = {r["object_id"] for r in rows if r["kind"] == "lost"}
    found = {r["object_id"] for r in rows if r["kind"] == "found"}
    groups = {r.get("look_alike_group") for r in rows if r.get("look_alike_group")}
    return (f"{len(lost & found)} objects with both reports, {len(lost - found)} lost-only, "
            f"{len(found - lost)} found-only, {len(groups)} look-alike groups")


def load(folder) -> tuple[list, list]:
    folder = Path(folder)
    problems, warnings = check(folder)
    if warnings:
        print(f"{len(warnings)} warning(s), e.g. {warnings[0]}")
    if problems:
        raise SystemExit("Fix these first:\n  " + "\n  ".join(problems))
    rows = read_rows(folder)
    lost, found = [], []
    print(f"embedding {len(rows)} reports ...")
    from app.ai import onnx_backend
    onnx_backend.KEEP.update({"clip_text", "clip_vision"})  # a laptop has the RAM; much faster
    for row in rows:
        lf, lt = parse_place(row.get("place"))
        text = f"{row['category']}. {row['title']}. {row.get('description', '')}"
        photos = []
        for name in filter(None, str(row.get("photos") or "").replace(",", ";").split(";")):
            photos.append(embeddings.embed_image(_photo_path(folder, name.strip()).read_bytes()))
        clip_t = embeddings.embed_clip_text(f"{row['title']}, {row['category']}")
        it = features.Item(
            category=row["category"], text=text, loc_from=lf, loc_to=lt,
            time_from=_dt(row["time_from"]), time_to=_dt(row["time_to"]),
            text_emb=embeddings.embed_text(text), clip_text_emb=clip_t, photo_embs=photos, id=row["id"],
        )
        it.object_id = row["object_id"]
        it.title = row["title"]
        (lost if row["kind"] == "lost" else found).append(it)
    return lost, found


def load_db(labels_path=None) -> tuple[list, list]:
    """The live app's reports (DATABASE_URL), with the embeddings the app already stored, so no AI models
    or photos are needed. Which lost and found reports are the same object comes from handovers both sides
    confirmed, plus an optional labels CSV (columns lost_id, found_id) for pairs the team knows by hand;
    a row with found_id "skip" leaves that lost report out (e.g. a duplicate), lost_id "skip" a found report
    (e.g. a pair nobody could confirm)."""
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from app.db import Match, Report, SessionLocal
    pairs, skip = [], set()
    if labels_path:
        with open(labels_path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                lid, fid = str(row["lost_id"]).strip().lower(), str(row["found_id"]).strip().lower()
                if fid == "skip":
                    skip.add(("lost", int(lid)))
                elif lid == "skip":
                    skip.add(("found", int(fid)))
                else:
                    pairs.append((int(row["lost_id"]), int(row["found_id"])))
    with SessionLocal() as db:
        reports = db.scalars(select(Report).options(selectinload(Report.photos), selectinload(Report.user))).all()
        pairs += [(m.lost_id, m.found_id) for m in db.scalars(select(Match).where(Match.status == "handed_over"))]
        # same object: join every labelled pair into one group (a found item reported twice, say)
        group = {}
        def root(k):
            while group.get(k, k) != k:
                k = group[k]
            return k
        for a, b in pairs:
            group[root(("L", a))] = root(("F", b))
        lost, found = [], []
        for r in reports:
            if (r.kind, r.id) in skip or (r.user.email.endswith("@demo.seed") or (r.user.cms_id or "").startswith("9990")) or r.kind not in ("lost", "found") or r.text_emb is None:
                continue
            it = features.item_from_report(r)
            it.object_id = "-".join(map(str, root(("L" if r.kind == "lost" else "F", r.id))))
            it.title, it.user_id = r.title, r.user_id
            (lost if r.kind == "lost" else found).append(it)
    print(f"database: {len(lost)} lost, {len(found)} found reports, {len(pairs)} labelled pairs")
    return lost, found


def load_any(data=None, db=False, labels=None):
    return load_db(labels) if db else load(data)


def build_pairs(lost, found, use_filters=True):
    """Returns list of (lost_index, found_index, features_dict, label)."""
    pairs = []
    for i, L in enumerate(lost):
        for j, F in enumerate(found):
            uid = getattr(L, "user_id", None)
            if uid is not None and uid == getattr(F, "user_id", None):
                continue  # the app never shows people their own reports
            if use_filters and not features.passes_filters(L, F):
                continue
            pairs.append((i, j, features.compute(L, F), int(L.object_id == F.object_id)))
    return pairs


def X_y(pairs):
    X = np.array([features.vector(p[2]) for p in pairs], dtype=np.float32)
    y = np.array([p[3] for p in pairs])
    return X, y
