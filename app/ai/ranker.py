"""Random Forest that combines the pair features into a match probability.

Stored as numpy arrays (app/models/ranker.npz, see forest.py). A default model trained on simulated pairs ships with the app
(scripts/train_ranker.py --synthetic). Retrain it on your real
evaluation objects with scripts/train_ranker.py --data eval/real.
If no model file exists, a hand-weighted logistic score is used instead.
"""
import logging
import math
from functools import lru_cache

import numpy as np

from ..config import RANKER_PATH
from .features import FEATURES, vector

log = logging.getLogger("khogya.ranker")


@lru_cache
def _model():
    if RANKER_PATH.exists():
        from .forest import NumpyForest
        m = NumpyForest(RANKER_PATH)
        if m.features == FEATURES:
            return m
        log.warning("ranker features changed; ignoring %s", RANKER_PATH)
    return None


def reload():
    _model.cache_clear()


def fallback_score(f: dict) -> float:
    z = -3.0
    z += 5.0 * f["text_sim"] + 1.5 * f["keyword_overlap"]
    if f["has_image_pair"]:
        z += 6.0 * (f["image_sim"] - 0.6)
    if f["has_cross"]:
        z += 10.0 * (f["cross_sim"] - 0.22)
    if f["place_known"]:
        z += 1.5 * math.exp(-f["place_dist_m"] / 200) + 0.5 * f["same_zone"]
    z -= 0.02 * f["time_gap_h"]
    return 1 / (1 + math.exp(-z))


def score_many(feats: list) -> list:
    if not feats:
        return []
    m = _model()
    if m is None:
        return [fallback_score(f) for f in feats]
    X = np.array([vector(f) for f in feats], dtype=np.float32)
    return [float(p) for p in m.predict(X)]


def model_info() -> str:
    return "Random Forest" if _model() is not None else "weighted fallback (no trained model)"
