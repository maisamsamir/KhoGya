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
# (see context_factor), so they can't outweigh the description and photo.
CONTENT_FEATURES = ["text_sim", "keyword_overlap", "image_sim", "has_image_pair", "cross_sim", "has_cross"]
CONTENT_IDX = [FEATURES.index(k) for k in CONTENT_FEATURES]
# +1: a higher value can only raise the score, never lower it
MONOTONIC = {"text_sim": 1, "keyword_overlap": 1, "image_sim": 1, "cross_sim": 1}

STOPWORDS = set("""a an the and or of in on at to for with my i it is was this that near from by
it's its have has had me left lost found some one black white""".split()) - {"black", "white"}
_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set:
    return {t for t in _TOKEN.findall((text or "").lower()) if t not in STOPWORDS and len(t) > 1}


# Words almost every report of a kind uses: they say little about which item it is, so a shared brand,
# name or model ("Crofton", "A54", "Ali") counts 4x as much as a shared "bottle" or "phone".
COMMON_WORDS = {w for c in config.CATEGORIES for w in _TOKEN.findall(c.lower())} | set("""
    bottle waterbottle phone mobile wallet purse card cards id key keys bag backpack laptop tablet charger cable
    earbuds headphones glasses watch ring bracelet book notebook calculator umbrella jacket bottle cap lid case cover
    colour color colored coloured small big large medium new old good condition dark light item thing plastic steel
    metal leather cloth fabric some lost found near inside outside side front back top bottom pocket strap
""".split())
COMMON_WEIGHT = 0.25


def _word_tokens(text: str) -> set:
    """tokens() plus joined neighbours, so "water bottle" also matches "waterbottle"."""
    words = [t for t in _TOKEN.findall((text or "").lower()) if len(t) > 1]
    out = {t for t in words if t not in STOPWORDS}
    for a, b in zip(words, words[1:]):
        if a not in STOPWORDS and b not in STOPWORDS:
            out.add(a + b)
    return out


def _weight(word: str) -> float:
    """COMMON_WEIGHT for a common word or two common words written together ("waterbottle"), else 1."""
    common = word in COMMON_WORDS or any(
        word[:i] in COMMON_WORDS and word[i:] in COMMON_WORDS for i in range(2, len(word) - 1))
    return COMMON_WEIGHT if common else 1.0


def keyword_overlap(a_text: str, b_text: str) -> float:
    """Share of words in common, 0-1, with rare words (brands, names, models) counting more than common ones."""
    a, b = _word_tokens(a_text), _word_tokens(b_text)
    if not a or not b:
        return 0.0
    # a joined pair only counts when the other side wrote it as one word
    shared = sum(_weight(w) for w in a & b)
    wa, wb = sum(_weight(w) for w in tokens(a_text)), sum(_weight(w) for w in tokens(b_text))
    return min(1.0, shared / max(1e-6, (wa + wb) / 2))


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
    # An item can't be found before it was lost. A few hours early is kept but scored down hard
    # (see early_fit), since people misremember times; further than EARLY_SLACK_H it's dropped.
    if found.time_to < lost.time_from - timedelta(hours=max(config.EARLY_GRACE_H, config.EARLY_SLACK_H)):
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
    f["keyword_overlap"] = keyword_overlap(lost.text, found.text)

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
    # hours the found report ends before the loss started (0 when it was found during or after)
    f["early_h"] = float(max((lost.time_from - found.time_to).total_seconds() / 3600, 0.0))
    from . import colour
    f.update(colour.compare(lost, found))
    return f


def vector(f: dict) -> list:
    return [f[k] for k in FEATURES]


def content_vector(f: dict) -> list:
    return [f[k] for k in CONTENT_FEATURES]


def place_fit(f: dict) -> float | None:
    """1 = same place, about 0.75 at 90 m, 0.2 at 310 m, 0.06 at 600 m. None if a place is missing."""
    if not f.get("place_known"):
        return None
    return 1.0 / (1.0 + (f["place_dist_m"] / config.PLACE_SCALE_M) ** 2)


def time_fit(f: dict) -> float:
    """Found after the loss, which is normal: 1 = during the lost window, 0.5 three days later, 0.25 nine days later."""
    return 1.0 / (1.0 + f.get("time_gap_h", 0.0) / 72.0)


def early_fit(f: dict) -> float:
    """Found report ends before the loss started, which is suspicious: 1 within EARLY_GRACE_H hours,
    then halves every EARLY_HALF_H hours."""
    over = max(0.0, f.get("early_h", 0.0) - config.EARLY_GRACE_H)
    return 0.5 ** (over / max(config.EARLY_HALF_H, 1e-6))


def context_factor(f: dict, place_weight: float | None = None) -> float:
    """Score multiplier from place and time: 1 for the same place and time, down to
    (1 - PLACE_WEIGHT) x (1 - TIME_WEIGHT) for far away and much later."""
    pw = config.PLACE_WEIGHT if place_weight is None else place_weight
    p = place_fit(f)
    p = config.PLACE_UNKNOWN_FIT if p is None else p
    return (1.0 - pw * (1.0 - p)) * (1.0 - config.TIME_WEIGHT * (1.0 - time_fit(f)))


def photo_fit_bar(f: dict) -> float:
    """How well one side's photo fits the other side's words, 0-1. Capped low when the photo shows another colour
    than the words say: CLIP's overall fit hardly notices colour."""
    v = _scale(f["cross_sim"], 0.17, 0.30)
    cf = f.get("colour_fit")
    if cf is not None and cf < 1:
        v = min(v, 0.3 + 0.7 * cf)
    return v


def evidence_bars(f: dict) -> list:
    """(value, weight) of the description/photo bars shown under "Why this match". The photo-to-photo bar counts
    double, so the photo leads when both reports have one. Without a photo pair the photo-fit bar counts half, so
    the description leads."""
    bars = []
    pair = bool(f.get("has_image_pair"))
    if pair:
        bars.append((_scale(f["image_sim"], 0.5, 0.95), 2.0))
    if f.get("has_cross"):
        bars.append((photo_fit_bar(f), 1.0 if pair else 0.5))
    bars.append((max(0.0, min(1.0, f.get("text_sim", 0.0))), 1.0))
    return bars


def lead_alike(f: dict) -> float:
    """How alike the items look on the bars the user sees (photos, photo fit, description), 0-1."""
    bars = evidence_bars(f)
    return sum(v * w for v, w in bars) / sum(w for _, w in bars)


def lead(content: float, f: dict, weight: float | None = None) -> float:
    """Blend the forest's score with lead_alike: photos lead when both sides have one, the description otherwise.
    Without a photo pair the blend leans further on the bars (LEAD_WEIGHT_NO_PHOTO): the forest learned that pairs
    without photos are less certain, which would punish an owner who simply has no photo of what they lost."""
    if weight is not None:
        b = weight
    else:
        b = config.LEAD_WEIGHT if f.get("has_image_pair") else max(config.LEAD_WEIGHT, config.LEAD_WEIGHT_NO_PHOTO)
    return (1.0 - b) * content + b * lead_alike(f)


def combine(content: float, f: dict, weight: float | None = None, lead_weight: float | None = None) -> float:
    """Final match score from the forest's description/photo score:
    1. lean on the photo (both have one) or the description (otherwise), see lead();
    2. a far place lowers it by up to `weight` (PLACE_WEIGHT), a late find by up to TIME_WEIGHT;
    3. a found report filed before the loss is cut by up to EARLY_WEIGHT more;
    4. clearly different colours cut it by COLOUR_WEIGHT."""
    from .colour import factor
    early = 1.0 - config.EARLY_WEIGHT * (1.0 - early_fit(f))
    return lead(content, f, lead_weight) * context_factor(f, weight) * early * factor(f)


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
    early = f.get("early_h", 0.0)
    if early > config.EARLY_GRACE_H:
        out.append(f"Reported found {max(1, round(early))} h before you say you lost it")
    elif gap <= 0.01:
        out.append("Found during the time you lost it")
    elif gap < 24:
        out.append(f"Found {max(1, round(gap))} h after you lost it")
    else:
        out.append(f"Found {round(gap / 24)} day(s) after you lost it")
    return out


def _scale(x: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def breakdown(f: dict, reasons_list: list | None = None) -> list:
    """The "Why this match" rows: (label, value 0-1 or None, plain note). One row per clue, each with one meaning:
    Photos = the two photos compared; Photo fit = one side's photo compared with the other side's words;
    Description = the two descriptions compared (same % as the wording similarity), plus the words both use."""
    if not f:
        return []
    rows = []
    if f.get("has_image_pair"):
        v = _scale(f["image_sim"], 0.5, 0.95)
        rows.append(("Photos", v, "the two photos look alike" if v >= 0.6 else
                     "the two photos look somewhat alike" if v >= 0.3 else "the two photos look different"))
    if f.get("has_cross"):
        v = photo_fit_bar(f)
        rows.append(("Photo fit", v, "the photo shows what was described" if v >= 0.6 else
                     "the photo partly fits the description" if v >= 0.3 else "the photo doesn't fit the description"))
    if not rows:
        rows.append(("Photos", None, "no photo to compare"))
    d = max(0.0, min(1.0, f.get("text_sim", 0.0)))
    note = "very similar" if d >= 0.75 else "fairly similar" if d >= 0.5 else "different"
    shared = next((r.split(": ", 1)[1] for r in (reasons_list or []) if r.startswith("Both mention: ")), "")
    rows.append(("Description", d, f"{note}; both say {shared}" if shared else note))
    cf = f.get("colour_fit")
    if cf is not None:
        a, b = f.get("colour_lost", ""), f.get("colour_found", "")
        src = " in the photo" if f.get("colour_from_photo") else ""
        rows.append(("Colour", cf, f"both {a}" if cf >= 1 else
                     f"similar: {a} vs {b}{src}" if cf > 0 else f"{a} vs {b}{src}"))
    if f.get("place_known"):
        dist = f["place_dist_m"]
        rows.append(("Place", place_fit(f), "same place" if dist <= 30 else f"about {int(round(dist, -1))} m apart"))
    else:
        rows.append(("Place", None, "place not given"))
    gap, early = f.get("time_gap_h", 0.0), f.get("early_h", 0.0)
    tnote = (f"found {max(1, round(early))} h before the loss" if early > config.EARLY_GRACE_H else
             "same time window" if gap <= 0.01 else
             (f"found {max(1, round(gap))} h later" if gap < 24 else f"found {round(gap / 24)} day(s) later"))
    rows.append(("Time", time_fit(f) * early_fit(f), tnote))
    return rows
