"""Turns a (lost, found) pair into numbers the ranker can use, plus the hard filters."""
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .. import locations
from .. import config
from ..config import MAX_DAYS_BETWEEN

FEATURES = [
    "text_sim",        # Sentence Transformer cosine of the two descriptions
    "keyword_overlap", # share of words in common (what the keyword baseline uses)
    "image_sim",       # best CLIP cosine between a lost photo and a found photo
    "has_image_pair",  # 1 if both sides have photos
    "cross_sim",       # best CLIP cosine between one side's text and the other side's photo
    "has_cross",       # 1 if cross_sim could be computed
    "place_dist_m",    # metres between the two places (routes count as paths)
    "place_known",     # 1 if both sides gave a place
    "same_zone",       # 1 if they share a campus zone
    "time_gap_h",      # hours between when it was lost and when it was found (0 if overlapping)
    "lost_window_h",   # how unsure the owner is about the time
]

# What the Random Forest is trained on: how alike the two items are. Place and time are left out on purpose
# (see context_fit), so they can't outweigh the description and photo.
CONTENT_FEATURES = ["text_sim", "keyword_overlap", "image_sim", "has_image_pair", "cross_sim", "has_cross"]
CONTENT_IDX = [FEATURES.index(k) for k in CONTENT_FEATURES]
# +1: a higher value can only raise the score, never lower it
MONOTONIC = {"text_sim": 1, "keyword_overlap": 1, "image_sim": 1, "cross_sim": 1}

STOPWORDS = set("""a an the and or of in on at to for with my i it is was this that near from by
it's its have has had me left lost found some one black white""".split()) - {"black", "white"}
_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set:
    return {t for t in _TOKEN.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1}


@dataclass
class Item:
    category: str
    text: str
    loc_from: int | None
    loc_to: int | None
    time_from: datetime
    time_to: datetime
    text_emb: np.ndarray | None = None
    clip_text_emb: np.ndarray | None = None
    photo_embs: list = field(default_factory=list)
    id: object = None


def item_from_report(r) -> Item:
    from ..db import bytes_to_vec
    return Item(
        category=r.category, text=r.text, loc_from=r.loc_from, loc_to=r.loc_to,
        time_from=r.time_from, time_to=r.time_to,
        text_emb=bytes_to_vec(r.text_emb), clip_text_emb=bytes_to_vec(r.clip_text_emb),
        photo_embs=[bytes_to_vec(p.emb) for p in r.photos if p.emb is not None], id=r.id,
    )


def passes_filters(lost: Item, found: Item) -> bool:
    """Hard rules applied before any ranking."""
    if lost.category != found.category and "Other" not in (lost.category, found.category):
        return False
    # An item can't be found before it was lost (1 hour slack for clock mistakes)
    if found.time_to < lost.time_from - timedelta(hours=1):
        return False
    if found.time_from > lost.time_to + timedelta(days=MAX_DAYS_BETWEEN):
        return False
    if config.MAX_PLACE_DISTANCE_M > 0:
        d = locations.place_distance_m(lost.loc_from, lost.loc_to, found.loc_from, found.loc_to)
        if d is not None and d > config.MAX_PLACE_DISTANCE_M:
            return False
    return True


def _best(a_list, b_list):
    best = None
    for a in a_list:
        for b in b_list:
            if a is None or b is None or a.shape != b.shape:
                continue
            s = float(np.dot(a, b))
            best = s if best is None else max(best, s)
    return best


def compute(lost: Item, found: Item) -> dict:
    f = {}
    if lost.text_emb is not None and found.text_emb is not None and lost.text_emb.shape == found.text_emb.shape:
        f["text_sim"] = float(np.clip(np.dot(lost.text_emb, found.text_emb), -1, 1))
    else:
        f["text_sim"] = 0.0
    ta, tb = tokens(lost.text), tokens(found.text)
    f["keyword_overlap"] = len(ta & tb) / max(1, min(len(ta), len(tb)))

    img = _best(lost.photo_embs, found.photo_embs)
    f["image_sim"], f["has_image_pair"] = (img, 1.0) if img is not None else (0.0, 0.0)

    cross = _best([lost.clip_text_emb], found.photo_embs)
    c2 = _best([found.clip_text_emb], lost.photo_embs)
    if c2 is not None:
        cross = c2 if cross is None else max(cross, c2)
    f["cross_sim"], f["has_cross"] = (cross, 1.0) if cross is not None else (0.0, 0.0)

    d = locations.place_distance_m(lost.loc_from, lost.loc_to, found.loc_from, found.loc_to)
    f["place_dist_m"], f["place_known"] = (min(d, 2000.0), 1.0) if d is not None else (600.0, 0.0)
    f["same_zone"] = 1.0 if locations.zone_overlap(lost.loc_from, lost.loc_to, found.loc_from, found.loc_to) else 0.0

    gap = (found.time_from - lost.time_to).total_seconds() / 3600
    f["time_gap_h"] = float(min(max(gap, 0.0), 24 * MAX_DAYS_BETWEEN))
    f["lost_window_h"] = float(min(max((lost.time_to - lost.time_from).total_seconds() / 3600, 0.0), 24 * 14))
    return f


def vector(f: dict) -> list:
    return [f[k] for k in FEATURES]


def content_vector(f: dict) -> list:
    return [f[k] for k in CONTENT_FEATURES]


def place_fit(f: dict) -> float | None:
    """1 = same place, about 0.5 at 280 m, about 0.1 at 900 m. None if a place is missing."""
    return math.exp(-f["place_dist_m"] / 400) if f.get("place_known") else None


def time_fit(f: dict) -> float:
    """1 = found during the lost window, 0.5 two days later, 0.25 six days later."""
    return 1.0 / (1.0 + f.get("time_gap_h", 0.0) / 48.0)


def context_fit(f: dict) -> float:
    """How well place and time fit, 0-1. An unknown place counts as neutral (0.5)."""
    p = place_fit(f)
    return ((0.5 if p is None else p) + time_fit(f)) / 2


def combine(content: float, f: dict, weight: float | None = None) -> float:
    """Final match score: description/photo score, nudged down by at most `weight` when place and time fit badly."""
    w = config.CONTEXT_WEIGHT if weight is None else weight
    return content * (1.0 - w + w * context_fit(f))


def reasons(f: dict, lost: Item, found: Item) -> list:
    """Plain-language reasons shown next to a match."""
    out = []
    ts = f["text_sim"]
    if ts >= 0.75:
        out.append(f"Descriptions are very similar ({ts:.0%})")
    elif ts >= 0.5:
        out.append(f"Descriptions are fairly similar ({ts:.0%})")
    if f["has_image_pair"]:
        s = f["image_sim"]
        if s >= 0.85:
            out.append("Photos look almost the same")
        elif s >= 0.7:
            out.append("Photos look alike")
        else:
            out.append("Photos look different")
    if f["has_cross"] and f["cross_sim"] >= 0.27:
        out.append("The photo fits the description")
    common = sorted(tokens(lost.text) & tokens(found.text))
    if common:
        out.append("Both mention: " + ", ".join(common[:5]))
    if f["place_known"]:
        d = f["place_dist_m"]
        route = (lost.loc_to and lost.loc_to != lost.loc_from)
        if d <= 30:
            out.append("Found on your route" if route else "Found at the same place")
        elif d <= 300:
            out.append(f"Found about {int(round(d, -1))} m from {'your route' if route else 'where you lost it'}")
        elif f["same_zone"]:
            out.append("Found in the same part of campus")
    gap = f["time_gap_h"]
    if gap <= 0.01:
        out.append("Found during the time you lost it")
    elif gap < 24:
        out.append(f"Found {max(1, round(gap))} h after you lost it")
    else:
        out.append(f"Found {round(gap / 24)} day(s) after you lost it")
    return out


def _scale(x: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def breakdown(f: dict) -> list:
    """How well each signal fits, 0–1, for the "Why this match" bars: (label, value or None, note).

    The match % comes from the description and photo; place and time only nudge it, so these aren't exact shares."""
    if not f:
        return []
    img = _scale(f["image_sim"], 0.5, 0.95) if f.get("has_image_pair") else None
    fit = _scale(f["cross_sim"], 0.17, 0.30) if f.get("has_cross") else None
    if img is not None and fit is not None:
        # two checks: do the photos look alike, and does the photo show what the other person described
        photo = (img + fit) / 2
        note = ("photos alike, but don't fit the description" if img >= 0.7 and fit < 0.5 else
                "photo doesn't look alike" if img < 0.5 else "photos alike and fit the description")
    elif img is not None:
        photo, note = img, "photos compared"
    elif fit is not None:
        photo, note = fit, ("photo fits the description" if fit >= 0.5 else "photo doesn't fit the description")
    else:
        photo, note = None, "no photo to compare"
    desc = max(f.get("text_sim", 0.0), f.get("keyword_overlap", 0.0))
    if f.get("place_known"):
        d = f["place_dist_m"]
        place, pnote = place_fit(f), ("same place" if d <= 30 else f"about {int(round(d, -1))} m apart")
    else:
        place, pnote = None, "place not given"
    gap = f.get("time_gap_h", 0.0)
    time = time_fit(f)
    tnote = "same time window" if gap <= 0.01 else (f"{max(1, round(gap))} h later" if gap < 24 else f"{round(gap / 24)} day(s) later")
    return [("Photo", photo, note), ("Description", max(0.0, min(1.0, desc)), "wording compared"),
            ("Place", place, pnote), ("Time", time, tnote)]
