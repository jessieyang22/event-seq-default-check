"""Repeated stratified CV, out-of-fold scores, and bootstrap intervals."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def oof_scores(model, X, y, repeats=20, folds=5, seed=0):
    P = np.zeros((repeats, len(y)))
    for r in range(repeats):
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(X, y):
            m = clone(model).fit(X[tr], y[tr])
            P[r, te] = m.predict_proba(X[te])[:, 1]
    return P


def top_decile_capture(y, s):
    k = int(np.ceil(0.1 * len(y)))
    idx = np.argsort(-s)[:k]
    return y[idx].sum() / y.sum()


def summarize(y, P, base_P=None, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pr_rep = [average_precision_score(y, p) for p in P]
    roc_rep = [roc_auc_score(y, p) for p in P]
    s = P.mean(0)
    out = {
        "pr_auc": float(np.mean(pr_rep)),
        "pr_auc_rep_min": float(np.min(pr_rep)),
        "pr_auc_rep_max": float(np.max(pr_rep)),
        "roc_auc": float(np.mean(roc_rep)),
        "top10_capture": float(top_decile_capture(y, s)),
    }
    boots, diffs = [], []
    b = base_P.mean(0) if base_P is not None else None
    n = len(y)
    while len(boots) < n_boot:
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        v = average_precision_score(y[i], s[i])
        boots.append(v)
        if b is not None:
            diffs.append(v - average_precision_score(y[i], b[i]))
    out["pr_auc_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    if b is not None:
        out["diff_vs_base"] = float(np.mean(diffs))
        out["diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        out["p_better"] = float(np.mean(np.array(diffs) > 0))
    return out
