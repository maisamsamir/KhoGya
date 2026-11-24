"""A trained scikit-learn Random Forest stored as plain numpy arrays.

Importing scikit-learn costs ~100 MB of RAM, too much for a 512 MB free server, so
scripts/train_ranker.py exports the trees to an .npz file and the app predicts with numpy.
"""
import numpy as np


def export(model, features, path):
    trees = model.estimators_
    off, parts = [0], {k: [] for k in ("left", "right", "feature", "threshold", "proba")}
    pos = list(model.classes_).index(1)
    for est in trees:
        t = est.tree_
        n = t.node_count
        base = off[-1]
        left = np.where(t.children_left >= 0, t.children_left + base, -1)
        right = np.where(t.children_right >= 0, t.children_right + base, -1)
        v = t.value[:, 0, :]
        proba = v[:, pos] / np.maximum(v.sum(1), 1e-12)
        parts["left"].append(left); parts["right"].append(right)
        parts["feature"].append(t.feature); parts["threshold"].append(t.threshold); parts["proba"].append(proba)
        off.append(base + n)
    np.savez_compressed(
        path, roots=np.array(off[:-1], dtype=np.int64), features=np.array(features),
        **{k: np.concatenate(v) for k, v in parts.items()},
    )


class NumpyForest:
    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.features = [str(f) for f in d["features"]]
        self.roots = d["roots"]
        self.left, self.right = d["left"].astype(np.int64), d["right"].astype(np.int64)
        self.feature, self.threshold = d["feature"].astype(np.int64), d["threshold"].astype(np.float64)
        self.proba = d["proba"].astype(np.float64)

    def predict(self, X) -> np.ndarray:
        """Probability of a true match for each row of X (same as predict_proba(X)[:, 1])."""
        X = np.asarray(X, dtype=np.float32).astype(np.float64)
        n = len(X)
        out = np.zeros(n)
        rows = np.arange(n)
        for r in self.roots:
            node = np.full(n, r, dtype=np.int64)
            while True:
                leaf = self.left[node] < 0
                if leaf.all():
                    break
                f = self.feature[node]
                go_left = X[rows, np.where(leaf, 0, f)] <= self.threshold[node]
                nxt = np.where(go_left, self.left[node], self.right[node])
                node = np.where(leaf, node, nxt)
            out += self.proba[node]
        return out / len(self.roots)
