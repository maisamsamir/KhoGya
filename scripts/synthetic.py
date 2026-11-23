"""Simulated pair features, used only to ship a sensible default model before
real evaluation data exists. Distributions are rough guesses for MiniLM + CLIP ViT-B/32."""
import numpy as np

from app.ai.features import FEATURES


def generate(n_lost=1500, negatives=6, seed=7):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    clip = lambda x, a=-1, b=1: float(np.clip(x, a, b))
    for _ in range(n_lost):
        lost_has_photo = rng.random() < 0.4
        window = float(rng.uniform(0.5, 48))
        for k in range(negatives + 1):
            pos = k == 0
            look = (not pos) and rng.random() < 0.35  # look-alike of the same type
            f = {}
            mu_t = 0.72 if pos else (0.62 if look else 0.42)
            f["text_sim"] = clip(rng.normal(mu_t, 0.13), 0, 1)
            f["keyword_overlap"] = float(rng.beta(4, 3) if pos else (rng.beta(3, 3) if look else rng.beta(1.3, 4)))
            if lost_has_photo:
                mu_i = 0.87 if pos else (0.8 if look else 0.7)
                f["image_sim"], f["has_image_pair"] = clip(rng.normal(mu_i, 0.06), 0, 1), 1.0
            else:
                f["image_sim"], f["has_image_pair"] = 0.0, 0.0
            mu_c = 0.29 if pos else (0.275 if look else 0.245)
            f["cross_sim"], f["has_cross"] = clip(rng.normal(mu_c, 0.025), 0, 1), 1.0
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
