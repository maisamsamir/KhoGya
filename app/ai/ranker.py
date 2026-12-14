"""Scores a (lost, found) pair in two steps.

1. How alike are the two items? A Random Forest looks only at the description and photo signals
   (features.CONTENT_FEATURES) and gives a probability that they're the same item.
2. Does place and time fit? features.combine() lowers that probability by up to PLACE_WEIGHT (50%)
   for a far place and TIME_WEIGHT (15%) for a late find, and by COLOUR_WEIGHT when the colours
   clearly differ. These can't lift a weak description/photo match.

The forest is stored as numpy arrays (app/models/ranker.npz, see forest.py). A default model trained on
simulated pairs ships with the app (scripts/train_ranker.py --synthetic). Retrain it on your real
evaluation objects with scripts/train_ranker.py --data eval/real --synthetic.
If no model file exists, a hand-weighted score is used for step 1 instead.
"""
import logging
import math
from functools import lru_cache

import numpy as np

from ..config import RANKER_PATH
from .features import CONTENT_FEATURES, combine, content_vector

log = logging.getLogger("khogya.ranker")


@lru_cache
def _model():
    if RANKER_PATH.exists():
        from .forest import NumpyForest
        m = NumpyForest(RANKER_PATH)
        if m.features == CONTENT_FEATURES:
            return m
        log.warning("ranker features changed; ignoring %s (retrain with scripts/train_ranker.py)", RANKER_PATH)
    return None


def reload():
    _model.cache_clear()


def fallback_content(f: dict) -> float:
    """Hand-set weights for description and photo, used only when there's no trained model."""
    z = -3.0
    z += 5.0 * f["text_sim"] + 1.5 * f["keyword_overlap"]
    if f["has_image_pair"]:
        z += 6.0 * (f["image_sim"] - 0.6)
    if f["has_cross"]:
        z += 10.0 * (f["cross_sim"] - 0.22)
    return 1 / (1 + math.exp(-z))


def fallback_score(f: dict) -> float:
    return combine(fallback_content(f), f)


def content_many(feats: list) -> list:
    """Step 1 only: the description/photo probability for each pair."""
    if not feats:
        return []
    m = _model()
    if m is None:
        return [fallback_content(f) for f in feats]
    X = np.array([content_vector(f) for f in feats], dtype=np.float32)
    return [float(p) for p in m.predict(X)]


def score_many(feats: list) -> list:
    return [combine(p, f) for p, f in zip(content_many(feats), feats)]


def model_info() -> str:
    base = "Random Forest" if _model() is not None else "weighted fallback (no trained model)"
    return base + " on description + photo, place and time as a soft nudge"
