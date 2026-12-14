"""Simulated pair features, used to give the Random Forest enough examples to learn from.

The levels follow what the app measured on the team's real reports in the live database
(2026-12-14: 6 confirmed pairs, 3 same-type look-alikes, 32 other wrong pairs), with extra spread
so the forest doesn't learn those few numbers by heart:

    measured (mean)            right item   look-alike   other item
    description (MiniLM)          0.76         0.63         0.31
    shared words (weighted)       0.61         0.31         0.03
    photo vs photo (CLIP)         0.81         0.57         0.60
    photo vs words (CLIP)         0.292        0.285        0.232

The first version used rough guesses that put a right item's photos at 0.87 and a look-alike's at
0.80. Real phone photos of the same item measure lower (about 0.81), so the forest wrongly treated
real matches as look-alikes and kept their scores near 50-60%.
"""
import numpy as np

from app.ai.features import FEATURES

# (mean, spread) per kind of pair: right item, look-alike of the same type, other item
TEXT = {"pos": (0.76, 0.09), "look": (0.63, 0.09), "neg": (0.32, 0.15)}
WORDS = {"pos": (3.0, 2.0), "look": (2.0, 4.0), "neg": (0.5, 9.0)}  # beta(a, b) parameters
PHOTO = {"pos": (0.81, 0.05), "look": (0.66, 0.07), "neg": (0.60, 0.07)}
FIT = {"pos": (0.292, 0.025), "look": (0.278, 0.025), "neg": (0.232, 0.03)}


def generate(n_lost=1500, negatives=6, seed=7, look_share=0.35):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    clip = lambda x, a=0.0, b=1.0: float(np.clip(x, a, b))
    for _ in range(n_lost):
        lost_has_photo = rng.random() < 0.4
        window = float(rng.uniform(0.5, 48))
        for k in range(negatives + 1):
            kind = "pos" if k == 0 else ("look" if rng.random() < look_share else "neg")
            f = {"text_sim": clip(rng.normal(*TEXT[kind])),
                 "keyword_overlap": float(rng.beta(*WORDS[kind]))}
            if lost_has_photo:
                f["image_sim"], f["has_image_pair"] = clip(rng.normal(*PHOTO[kind])), 1.0
            else:
                f["image_sim"], f["has_image_pair"] = 0.0, 0.0
            f["cross_sim"], f["has_cross"] = clip(rng.normal(*FIT[kind])), 1.0
            pos = kind == "pos"
            if rng.random() < 0.1:
                f["place_dist_m"], f["place_known"] = 600.0, 0.0
            else:
                d = rng.exponential(120) if pos else rng.uniform(0, 900) * rng.uniform(0.4, 1)
                f["place_dist_m"], f["place_known"] = float(min(d, 900)), 1.0
            f["same_zone"] = float(f["place_known"] and (f["place_dist_m"] < 250 or rng.random() < 0.15))
            f["time_gap_h"] = float(min(rng.exponential(10), 720) if pos else min(rng.exponential(30), 720))
            f["lost_window_h"] = window
            rows.append([f[k] for k in FEATURES])
            labels.append(int(pos))
    return np.array(rows, dtype=np.float32), np.array(labels)
