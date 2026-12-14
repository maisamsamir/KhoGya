"""Evaluate Khogya's matcher against a keyword-search baseline.

    python -m scripts.evaluate --data eval/real
    python -m scripts.evaluate --db --labels eval/live/labels.csv   # the live app's reports (DATABASE_URL)
    AI_MODE=light python -m scripts.evaluate --data eval/sample     # quick run without models

The Random Forest is evaluated two ways, so results aren't overstated: 5-fold cross-validation
grouped by lost report, and a separate 70/30 held-out split. An item is never scored by a model
that saw it during training. Reads <data>/reports.xlsx (the team's template) or reports.csv.
Writes <data>/results.md and <data>/results.json.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from app.ai import features
from app.ai.ranker import fallback_content
from app.config import AI_MODE, CONTEXT_WEIGHT, LEAD_WEIGHT, MATCH_THRESHOLD, TOP_K
from scripts.dataset import X_y, build_pairs, load_any
from scripts.train_ranker import content, make_model


def keyword_baseline(lost, found):
    """What a normal lost-and-found search does: pick the category, type keywords, sort by hits."""
    ranks = {}
    for i, L in enumerate(lost):
        q = features.tokens(L.text)
        scored = [(len(q & features.tokens(F.text)), j) for j, F in enumerate(found) if F.category == L.category]
        scored = [s for s in scored if s[0] > 0]
        # ties are broken pessimistically: the true item goes last among equal scores
        scored.sort(key=lambda s: (-s[0], found[s[1]].object_id == L.object_id))
        ranks[i] = [j for _, j in scored]
    return ranks


def rank_with(pairs, scores):
    """Ties are broken pessimistically (true match last among equal scores)."""
    by = {}
    for (i, j, _, label), s in zip(pairs, scores):
        by.setdefault(i, []).append((round(float(s), 6), j, label))
    return {i: [(s, j) for s, j, _ in sorted(v, key=lambda t: (-t[0], t[2]))] for i, v in by.items()}


def cv_scores(pairs, n_lost, folds=5, synthetic=False, seed=0):
    X, y = X_y(pairs)
    groups = np.array([p[0] for p in pairs])
    rng = np.random.default_rng(seed)
    fold_of = {i: f for i, f in zip(rng.permutation(n_lost), np.arange(n_lost) % folds)}
    out = np.zeros(len(pairs))
    syn = None
    if synthetic:
        from scripts.synthetic import generate
        syn = generate()
    for f in range(folds):
        test = np.array([fold_of[g] == f for g in groups])
        if not test.any():
            continue
        Xtr, ytr = X[~test], y[~test]
        w = np.ones(len(ytr))
        if syn is not None:
            Xtr, ytr = np.vstack([Xtr, syn[0]]), np.concatenate([ytr, syn[1]])
            w = np.concatenate([w * 5, np.ones(len(syn[1]))])
        if len(set(ytr)) < 2:
            out[test] = [fallback_content(p[2]) for p, t in zip(pairs, test) if t]
            continue
        m = make_model().fit(content(Xtr), ytr, sample_weight=w)
        out[test] = m.predict_proba(content(X[test]))[:, 1]
    return out


def holdout_scores(pairs, lost, test_frac=0.3, synthetic=False, seed=0):
    """Train on 70% of the lost reports, score the other 30%. Returns (scores for test pairs, test lost indexes)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lost))
    test_idx = set(int(i) for i in order[: max(1, round(len(lost) * test_frac))])
    X, y = X_y(pairs)
    test = np.array([p[0] in test_idx for p in pairs])
    Xtr, ytr, w = X[~test], y[~test], np.ones((~test).sum())
    if synthetic:
        from scripts.synthetic import generate
        sx, sy = generate()
        Xtr, ytr, w = np.vstack([Xtr, sx]), np.concatenate([ytr, sy]), np.concatenate([w * 5, np.ones(len(sy))])
    out = np.zeros(len(pairs))
    if len(set(ytr)) < 2:
        out[test] = [fallback_content(p[2]) for p, t in zip(pairs, test) if t]
    else:
        out[test] = make_model().fit(content(Xtr), ytr, sample_weight=w).predict_proba(content(X[test]))[:, 1]
    return out, test_idx


def with_context(pairs, content_scores, weight=None, lead_weight=None):
    """Final scores: the description/photo probability, led by photo or text and nudged by place and time
    (features.combine)."""
    return [features.combine(c, p[2], weight, lead_weight) for p, c in zip(pairs, content_scores)]


def margins(pairs, scores):
    """For each lost report with a true match: true match's score minus the best wrong candidate's.
    Bigger is safer; below 0 means a wrong item was ranked first."""
    by = {}
    for (i, _, _, label), s in zip(pairs, scores):
        by.setdefault(i, ([], []))[0 if label else 1].append(s)
    m = [max(t) - max(f or [0.0]) for t, f in by.values() if t]
    return (float(np.mean(m)), float(min(m))) if m else (float("nan"), float("nan"))


def metrics(lost, found, ranked, threshold=None, only=None):
    """ranked: {lost_index: [(score, found_index) ...] or [found_index ...]}; only: evaluate just these lost indexes"""
    idx = [i for i in range(len(lost)) if only is None or i in only]
    has_match = [i for i in idx if any(F.object_id == lost[i].object_id for F in found)]
    no_match = [i for i in idx if i not in has_match]
    top1 = top3 = mrr = 0
    for i in has_match:
        lst = ranked.get(i, [])
        if threshold is not None:
            lst = [t for t in lst if t[0] >= threshold]
        ids = [t[1] if isinstance(t, tuple) else t for t in lst]
        hit = [k for k, j in enumerate(ids) if found[j].object_id == lost[i].object_id]
        if hit:
            top1 += hit[0] == 0
            top3 += hit[0] < TOP_K
            mrr += 1 / (hit[0] + 1)
    n = max(1, len(has_match))
    res = {"lost_with_match": len(has_match), "top1": top1 / n, "top3": top3 / n, "mrr": mrr / n}
    if threshold is not None and no_match:
        ok = sum(1 for i in no_match if not [t for t in ranked.get(i, []) if t[0] >= threshold])
        res["no_match_correct"] = ok / len(no_match)
        res["lost_without_match"] = len(no_match)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="dataset folder (reports.xlsx + photos/)")
    ap.add_argument("--db", action="store_true", help="use the live app's reports from DATABASE_URL instead")
    ap.add_argument("--labels", help="with --db: CSV of lost_id,found_id pairs that are the same object")
    ap.add_argument("--out", help="folder for results.md/json (default: --data, or eval/live with --db)")
    ap.add_argument("--with-synthetic", action="store_true", help="add simulated pairs to each training fold")
    a = ap.parse_args()
    if not a.data and not a.db:
        ap.error("give --data or --db")
    out = Path(a.out or a.data or "eval/live")
    out.mkdir(parents=True, exist_ok=True)
    lost, found = load_any(a.data, a.db, a.labels)
    print(f"{len(lost)} lost, {len(found)} found reports")

    all_pairs = build_pairs(lost, found, use_filters=False)
    pairs = build_pairs(lost, found, use_filters=True)
    true_total = sum(p[3] for p in all_pairs)
    true_kept = sum(p[3] for p in pairs)

    results = {}
    results["Keyword search (baseline)"] = metrics(lost, found, keyword_baseline(lost, found))
    results["Text model only"] = metrics(lost, found, rank_with(pairs, [p[2]["text_sim"] for p in pairs]))
    if any(p[2]["has_image_pair"] or p[2]["has_cross"] for p in pairs):
        sc = [p[2]["image_sim"] if p[2]["has_image_pair"] else p[2]["cross_sim"] for p in pairs]
        results["Photo (CLIP) only"] = metrics(lost, found, rank_with(pairs, sc))
    results["Khogya: filters + weighted score"] = metrics(
        lost, found, rank_with(pairs, with_context(pairs, [fallback_content(p[2]) for p in pairs])))
    rf_content = cv_scores(pairs, len(lost), synthetic=a.with_synthetic)
    rf = with_context(pairs, rf_content)
    results["Khogya: filters + Random Forest"] = metrics(lost, found, rank_with(pairs, rf))
    results[f"Khogya as shown to users (RF, >= {MATCH_THRESHOLD:.0%})"] = metrics(lost, found, rank_with(pairs, rf), MATCH_THRESHOLD)

    # 70/30 held-out check: the model never sees the 30% it is scored on
    ho, test_idx = holdout_scores(pairs, lost, synthetic=a.with_synthetic)
    ho = with_context(pairs, ho)
    test_pairs = [(p, sc) for p, sc in zip(pairs, ho) if p[0] in test_idx]
    holdout = {
        "Keyword search (baseline)": metrics(lost, found, keyword_baseline(lost, found), only=test_idx),
        "Khogya: filters + Random Forest": metrics(lost, found, rank_with([p for p, _ in test_pairs], [sc for _, sc in test_pairs]),
                                                   only=test_idx),
        f"Khogya as shown to users (>= {MATCH_THRESHOLD:.0%})": metrics(
            lost, found, rank_with([p for p, _ in test_pairs], [sc for _, sc in test_pairs]), MATCH_THRESHOLD, only=test_idx),
    }

    # best threshold for "no confident match"
    sweep = {}
    for th in np.arange(0.1, 0.91, 0.05):
        m = metrics(lost, found, rank_with(pairs, rf), th)
        sweep[round(float(th), 2)] = m

    # how much should place and time count? 0 = ignore them, 0.5 = can halve a score
    context_sweep = {w: metrics(lost, found, rank_with(pairs, with_context(pairs, rf_content, w)), MATCH_THRESHOLD)
                     for w in (0.0, 0.1, 0.2, 0.3, 0.5)}
    for w, m in context_sweep.items():
        m["margin_avg"], m["margin_worst"] = margins(pairs, with_context(pairs, rf_content, w))
    # how much should the photo (both sides have one) or the description (otherwise) lead? 0 = the forest alone
    lead_sweep = {b: metrics(lost, found, rank_with(pairs, with_context(pairs, rf_content, None, b)), MATCH_THRESHOLD)
                  for b in (0.0, 0.1, 0.2, 0.3, 0.5)}
    for b, m in lead_sweep.items():
        m["margin_avg"], m["margin_worst"] = margins(pairs, with_context(pairs, rf_content, None, b))

    lines = [f"# Khogya evaluation ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- Data: `{'live database' if a.db else a.data}`: {len(lost)} lost reports, {len(found)} found reports, AI {'embeddings stored by the app' if a.db else f'mode `{AI_MODE}`'}",
             f"- Filters keep {true_kept} of {true_total} true pairs ({true_kept / max(1, true_total):.0%}) "
             f"and cut candidates from {len(all_pairs)} to {len(pairs)} pairs",
             "- Random Forest scores use 5-fold cross-validation grouped by lost report", "",
             "| Method | Top-1 | Top-3 | MRR | 'No match' correct |", "|---|---|---|---|---|"]
    for k, m in results.items():
        nm = f"{m['no_match_correct']:.0%} of {m['lost_without_match']}" if "no_match_correct" in m else "n/a"
        lines.append(f"| {k} | {m['top1']:.0%} | {m['top3']:.0%} | {m['mrr']:.2f} | {nm} |")
    lines += ["", f"Held-out test: model trained on 70% of the lost reports, scored on the other {len(test_idx)} (30%):", "",
              "| Method | Top-1 | Top-3 | MRR | 'No match' correct |", "|---|---|---|---|---|"]
    for k, m in holdout.items():
        nm = f"{m['no_match_correct']:.0%} of {m['lost_without_match']}" if "no_match_correct" in m else "n/a"
        lines.append(f"| {k} | {m['top1']:.0%} | {m['top3']:.0%} | {m['mrr']:.2f} | {nm} |")
    lines += ["", "Threshold sweep (RF, as shown to users):", "", "| Threshold | Top-3 | 'No match' correct |", "|---|---|---|"]
    for th, m in sweep.items():
        lines.append(f"| {th:.2f} | {m['top3']:.0%} | {m.get('no_match_correct', float('nan')):.0%} |")
    for title, sweep_ in ((f"Place/time weight sweep (CONTEXT_WEIGHT, now {CONTEXT_WEIGHT}; 0 = place and time ignored)",
                           context_sweep),
                          (f"Photo/description lead sweep (LEAD_WEIGHT, now {LEAD_WEIGHT}; 0 = the forest alone)", lead_sweep)):
        lines += ["", title + ". Margin = true match's score minus the best wrong one (bigger is safer):", "",
                  "| Weight | Top-1 | Top-3 | 'No match' correct | Margin avg | Margin worst |", "|---|---|---|---|---|---|"]
        for w, m in sweep_.items():
            nm = f"{m['no_match_correct']:.0%}" if "no_match_correct" in m else "n/a"
            lines.append(f"| {w:.1f} | {m['top1']:.0%} | {m['top3']:.0%} | {nm} | {m['margin_avg']:+.3f} | {m['margin_worst']:+.3f} |")
    report = "\n".join(lines)
    print(report)
    (out / "results.md").write_text(report + "\n")
    (out / "results.json").write_text(json.dumps({"results": results, "holdout": holdout, "sweep": sweep,
                                                  "context_sweep": context_sweep, "lead_sweep": lead_sweep}, indent=1))


if __name__ == "__main__":
    main()
