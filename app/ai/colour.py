"""Colour check: does the colour one report states fit the other report's colour?

Colours come from the words people write ("green bottle", "navy blue bag"). When one side gives a
colour and the other side gives none but has a photo, CLIP is asked which colour the photo shows,
by comparing the photo with "a photo of a <colour> <item>" for each colour below.

Result per pair (colour_fit): 1 = same colour, about 0.75 = similar colours (grey vs black, blue vs
purple), 0 = clearly different (green vs black), None = can't tell (no colour given, or the photo is
unclear). The score is multiplied by 1 - COLOUR_WEIGHT x (1 - colour_fit), so similar colours lose a
little and clearly different ones lose a lot (see features.combine).
"""
import re
from functools import lru_cache

import numpy as np

from .. import config

# colour group -> words that mean it
GROUPS = {
    "black": ["black", "jet black", "charcoal"],
    "white": ["white", "off white", "offwhite", "ivory", "cream"],
    "grey": ["grey", "gray", "silver", "metallic", "steel"],
    "red": ["red", "maroon", "crimson", "burgundy", "scarlet"],
    "blue": ["blue", "navy", "sky blue", "skyblue", "teal", "turquoise", "cyan"],
    "green": ["green", "olive", "mint", "lime", "emerald"],
    "yellow": ["yellow", "golden", "gold", "mustard"],
    "orange": ["orange"],
    "pink": ["pink", "rose", "magenta"],
    "purple": ["purple", "violet", "lavender", "lilac"],
    "brown": ["brown", "beige", "tan", "khaki", "camel", "coffee", "wooden"],
    "clear": ["transparent", "see through", "seethrough"],
}
# pairs people mix up or that photos blur together: never called a clear mismatch
CLOSE = {frozenset(p) for p in [("black", "grey"), ("white", "grey"), ("white", "clear"), ("grey", "clear"),
                                  ("yellow", "orange"), ("yellow", "brown"), ("orange", "brown"), ("red", "pink"),
                                  ("pink", "purple"), ("blue", "purple"), ("blue", "green"), ("red", "orange"),
                                  ("white", "brown"), ("grey", "blue"), ("black", "blue"), ("black", "brown")]}
_WORD = {w: g for g, ws in GROUPS.items() for w in ws}
_PATTERN = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _WORD), key=len, reverse=True)) + r")\b")
PHOTO_COLOURS = [g for g in GROUPS if g != "clear"]


def colours_in(text: str) -> set:
    """Colour groups named in a text."""
    return {_WORD[m] for m in _PATTERN.findall((text or "").lower().replace("-", " "))}


def closeness(a: str, b: str) -> float:
    """1 = same colour, CLOSE_FIT = similar colours (navy vs purple, grey vs black), 0 = clearly different."""
    if a == b:
        return 1.0
    return config.COLOUR_CLOSE_FIT if frozenset((a, b)) in CLOSE else 0.0


def text_fit(a: set, b: set) -> float:
    """Best closeness between any colour named on one side and any on the other."""
    return max(closeness(x, y) for x in a for y in b)


@lru_cache(maxsize=64)
def _prompts(category: str):
    """CLIP text vectors for "a <colour> <category>", one row per colour in PHOTO_COLOURS. None in light mode."""
    from . import embeddings
    thing = (category or "item").split("/")[0].strip().lower()
    if thing == "other":
        thing = "object"
    with embeddings.holding_clip_text():
        rows = [embeddings.embed_clip_text(f"a {c} {thing}") for c in PHOTO_COLOURS]
    if any(r is None for r in rows):
        return None
    return np.stack(rows)


def photo_probs(photo_embs: list, category: str) -> dict | None:
    """How likely each colour is for the item in the photos (averaged over photos), or None."""
    embs = [e for e in photo_embs if e is not None]
    if not embs:
        return None
    P = _prompts(category)
    if P is None or P.shape[1] != embs[0].shape[0]:
        return None
    acc = np.zeros(len(PHOTO_COLOURS))
    for e in embs:
        z = 100.0 * (P @ e)
        z = np.exp(z - z.max())
        acc += z / z.sum()
    acc /= len(embs)
    return dict(zip(PHOTO_COLOURS, acc.tolist()))


def _photo_verdict(stated: set, probs: dict | None):
    """How well a photo shows the stated colour: (fit as in closeness(), or None if the photo is unclear;
    the colour the photo shows most)."""
    if not probs:
        return None, None
    top = max(probs, key=probs.get)
    if top in stated:
        return 1.0, top
    if probs[top] < config.COLOUR_PHOTO_SURE:
        return None, top
    return max(closeness(s, top) for s in stated), top


def compare(lost, found) -> dict:
    """Colour features for a pair of features.Item. Keys: colour_fit (0-1 or None), colour_lost, colour_found, colour_from_photo."""
    lc, fc = colours_in(lost.text), colours_in(found.text)
    out = {"colour_fit": None, "colour_lost": ", ".join(sorted(lc)), "colour_found": ", ".join(sorted(fc)),
           "colour_from_photo": 0.0}
    if lc and fc:
        out["colour_fit"] = text_fit(lc, fc)
        return out
    # one side names a colour: look at the other side's photo
    if lc and found.photo_embs:
        fit, seen = _photo_verdict(lc, photo_probs(found.photo_embs, found.category))
        if seen:
            out.update(colour_fit=fit, colour_found=seen, colour_from_photo=1.0)
    elif fc and lost.photo_embs:
        fit, seen = _photo_verdict(fc, photo_probs(lost.photo_embs, lost.category))
        if seen:
            out.update(colour_fit=fit, colour_lost=seen, colour_from_photo=1.0)
    return out


def factor(f: dict) -> float:
    """Score multiplier: 1 for the same colour or unknown, a little lower for similar colours, much lower for different."""
    cf = f.get("colour_fit")
    return 1.0 if cf is None else 1.0 - config.COLOUR_WEIGHT * (1.0 - cf)
