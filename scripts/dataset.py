"""Loads an evaluation dataset folder and builds labelled (lost, found) pairs.

Folder layout (see eval/README.md):
    reports.csv   one row per report
    photos/       image files referenced from reports.csv
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from app import locations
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


def load(folder) -> tuple[list, list]:
    folder = Path(folder)
    lost, found = [], []
    with open(folder / "reports.csv", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    print(f"embedding {len(rows)} reports ...")
    for row in rows:
        lf, lt = parse_place(row["place"])
        text = f"{row['category']}. {row['title']}. {row.get('description', '')}"
        photos = []
        for name in filter(None, (row.get("photos") or "").replace(",", ";").split(";")):
            photos.append(embeddings.embed_image((folder / "photos" / name.strip()).read_bytes()))
        clip_t = embeddings.embed_clip_text(f"{row['title']}, {row['category']}")
        it = features.Item(
            category=row["category"], text=text, loc_from=lf, loc_to=lt,
            time_from=datetime.fromisoformat(row["time_from"]), time_to=datetime.fromisoformat(row["time_to"]),
            text_emb=embeddings.embed_text(text), clip_text_emb=clip_t, photo_embs=photos, id=row["id"],
        )
        it.object_id = row["object_id"].strip()
        it.title = row["title"]
        (lost if row["kind"].strip().lower() == "lost" else found).append(it)
    return lost, found


def build_pairs(lost, found, use_filters=True):
    """Returns list of (lost_index, found_index, features_dict, label)."""
    pairs = []
    for i, L in enumerate(lost):
        for j, F in enumerate(found):
            if use_filters and not features.passes_filters(L, F):
                continue
            pairs.append((i, j, features.compute(L, F), int(L.object_id == F.object_id)))
    return pairs


def X_y(pairs):
    X = np.array([features.vector(p[2]) for p in pairs], dtype=np.float32)
    y = np.array([p[3] for p in pairs])
    return X, y
