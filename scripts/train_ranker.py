"""Train the Random Forest ranker and save it to app/models/ranker.npz.

The forest learns only from the description and photo signals (features.CONTENT_FEATURES).
Place and time are applied afterwards as a small nudge (CONTEXT_WEIGHT), not learned.

    python -m scripts.train_ranker --synthetic           # default model (no real data yet)
    python -m scripts.train_ranker --data eval/real      # your 40-60 real objects
    python -m scripts.train_ranker --data eval/real --synthetic   # both, real data weighted higher
    python -m scripts.train_ranker --db --labels eval/live/labels.csv --synthetic   # the live app's reports
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from app.ai.features import CONTENT_FEATURES, CONTENT_IDX, MONOTONIC
from app.config import RANKER_PATH


def make_model():
    """Forest over CONTENT_FEATURES. Fit it on content(X). Similarity features are monotonic:
    more similar can never mean a lower score."""
    return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                  class_weight="balanced_subsample", random_state=0, n_jobs=-1,
                                  monotonic_cst=[MONOTONIC.get(k, 0) for k in CONTENT_FEATURES])


def content(X):
    """Keep only the description/photo columns of a full feature matrix."""
    return X[:, CONTENT_IDX]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="evaluation dataset folder")
    ap.add_argument("--db", action="store_true", help="the live app's reports from DATABASE_URL")
    ap.add_argument("--labels", help="with --db: CSV of lost_id,found_id pairs that are the same object")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=str(RANKER_PATH))
    a = ap.parse_args()
    Xs, ys, ws = [], [], []
    if a.synthetic:
        from scripts.synthetic import generate
        X, y = generate()
        Xs.append(X); ys.append(y); ws.append(np.full(len(y), 1.0))
    if a.data or a.db:
        from scripts.dataset import X_y, build_pairs, load_any
        lost, found = load_any(a.data, a.db, a.labels)
        X, y = X_y(build_pairs(lost, found))
        print(f"real pairs: {len(y)} ({y.sum()} true matches)")
        Xs.append(X); ys.append(y); ws.append(np.full(len(y), 5.0 if a.synthetic else 1.0))
    if not Xs:
        ap.error("give --data or --db, and/or --synthetic")
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    m = make_model().fit(content(X), y, sample_weight=w)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    from app.ai.forest import export
    export(m, CONTENT_FEATURES, a.out)
    print(f"saved {a.out}  ({len(y)} pairs)")
    print("what the forest relies on (place and time are a fixed small nudge, not learned):")
    for name, imp in sorted(zip(CONTENT_FEATURES, m.feature_importances_), key=lambda t: -t[1]):
        print(f"  {name:16s} {imp:.3f}")


if __name__ == "__main__":
    main()
