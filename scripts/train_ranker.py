"""Train the Random Forest ranker and save it to app/models/ranker.joblib.

    python -m scripts.train_ranker --synthetic           # default model (no real data yet)
    python -m scripts.train_ranker --data eval/real      # your 40-60 real objects
    python -m scripts.train_ranker --data eval/real --synthetic   # both, real data weighted higher
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from app.ai.features import FEATURES
from app.config import RANKER_PATH


def make_model():
    return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3,
                                  class_weight="balanced_subsample", random_state=0, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="evaluation dataset folder")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=str(RANKER_PATH))
    a = ap.parse_args()
    Xs, ys, ws = [], [], []
    if a.synthetic:
        from scripts.synthetic import generate
        X, y = generate()
        Xs.append(X); ys.append(y); ws.append(np.full(len(y), 1.0))
    if a.data:
        from scripts.dataset import X_y, build_pairs, load
        lost, found = load(a.data)
        X, y = X_y(build_pairs(lost, found))
        print(f"real pairs: {len(y)} ({y.sum()} true matches)")
        Xs.append(X); ys.append(y); ws.append(np.full(len(y), 5.0 if a.synthetic else 1.0))
    if not Xs:
        ap.error("give --data and/or --synthetic")
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    m = make_model().fit(X, y, sample_weight=w)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": m, "features": FEATURES}, a.out, compress=3)
    print(f"saved {a.out}  ({len(y)} pairs)")
    for name, imp in sorted(zip(FEATURES, m.feature_importances_), key=lambda t: -t[1]):
        print(f"  {name:16s} {imp:.3f}")


if __name__ == "__main__":
    main()
