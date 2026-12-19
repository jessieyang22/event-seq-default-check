"""End to end: features, pretraining, evaluation. Writes results/."""
import json
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import load, pre_loan, loan_accounts_only  # noqa: E402
from features import hand_features  # noqa: E402
from events import tokenize, text_docs  # noqa: E402
from encoder import build_arrays, pretrain, embed  # noqa: E402
from evaluate import oof_scores, summarize  # noqa: E402

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
REPEATS = 20
torch.set_num_threads(4)


def logit(C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def main():
    trans, loans, acct, dist = load()
    loans = loans.sort_values("account_id").reset_index(drop=True)
    y = loans["bad"].values
    ids = loans["account_id"].values

    # point-in-time data
    t_cut = pre_loan(trans, loans)
    t_loan = loan_accounts_only(trans, loans)
    t_leak = loan_accounts_only(trans, loans, leaky=True)

    H = hand_features(t_loan, loans, acct, dist).loc[ids]
    H_leak = hand_features(t_leak, loans, acct, dist).loc[ids]
    H.to_csv(OUT / "hand_features_preloan.csv")

    # event encoder, pretrained on all 4,500 accounts' pre-cutoff histories
    tok, edges = tokenize(t_cut)
    kinds = sorted(tok["kind"].unique())
    vocab = {k: i + 1 for i, k in enumerate(kinds)}
    seqs = build_arrays(tok, vocab)
    sizes = (len(vocab), len(edges) + 1, 8, 8)
    model, hist = pretrain(seqs, sizes, epochs=4, seed=0)
    E = embed(model, seqs, ids)
    tok_leak, _ = tokenize(t_leak, edges)
    E_leak = embed(model, build_arrays(tok_leak, vocab), ids)

    # bag-of-events baseline (unsupervised TF-IDF + SVD on all accounts)
    docs = text_docs(tok)
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, token_pattern=r"\S+")
    Xall = tf.fit_transform(docs.values)
    svd = TruncatedSVD(32, random_state=0).fit(Xall)
    T = svd.transform(tf.transform(docs.loc[ids].values))

    Hn = H.values
    models = {
        "hand_gbm": (gbm(), Hn),
        "hand_logit": (logit(), Hn),
        "gru_logit": (logit(0.05), E),
        "tfidf_logit": (logit(0.05), T),
        "hand+gru_logit": (logit(0.05), np.hstack([Hn, E])),
        "hand+gru_gbm": (gbm(), np.hstack([Hn, PCA(16, random_state=0).fit_transform(E)])),
        "hand+tfidf_logit": (logit(0.05), np.hstack([Hn, T])),
        "LEAKY_hand_gbm": (gbm(), H_leak.values),
        "LEAKY_gru_logit": (logit(0.05), E_leak),
    }
    P = {name: oof_scores(m, X, y, repeats=REPEATS) for name, (m, X) in models.items()}
    res = {name: summarize(y, P[name], None if name == "hand_gbm" else P["hand_gbm"]) for name in P}

    # temporal holdout: train on loans granted before 1997, test on 1997-98
    split = pd.Timestamp("1997-01-01")
    tr = (loans["date"] < split).values
    te = ~tr
    temporal = {}
    for name, (m, X) in models.items():
        fit = m.fit(X[tr], y[tr])
        temporal[name] = float(average_precision_score(y[te], fit.predict_proba(X[te])[:, 1]))

    n_pre = t_loan.groupby("account_id").size()
    meta = {
        "n_loans": int(len(y)),
        "n_bad": int(y.sum()),
        "base_rate": float(y.mean()),
        "n_accounts_pretrain": int(len(seqs)),
        "n_events_pretrain": int(len(tok)),
        "n_events_preloan_loan_accounts": int(len(t_loan)),
        "n_events_all_loan_accounts": int(len(t_leak)),
        "median_preloan_events": float(n_pre.median()),
        "repeats": REPEATS,
        "folds": 5,
        "pretrain_loss": [round(h, 4) for h in hist],
        "temporal_train_n": int(tr.sum()), "temporal_train_bad": int(y[tr].sum()),
        "temporal_test_n": int(te.sum()), "temporal_test_bad": int(y[te].sum()),
        "temporal_test_base_rate": float(y[te].mean()),
        "n_loans_neg_balance_preloan": int((H["n_neg_bal"].values > 0).sum()),
        "n_bad_neg_balance_preloan": int(y[H["n_neg_bal"].values > 0].sum()),
        "n_loans_sanction_preloan": int((H["n_sanction"].values > 0).sum()),
        "n_bad_sanction_preloan": int(y[H["n_sanction"].values > 0].sum()),
    }
    json.dump({"meta": meta, "cv": res, "temporal_pr_auc": temporal},
              open(OUT / "metrics.json", "w"), indent=2)
    rows = []
    for name, r in res.items():
        rows.append({"model": name, "pr_auc": r["pr_auc"], "ci_lo": r["pr_auc_ci"][0], "ci_hi": r["pr_auc_ci"][1],
                     "roc_auc": r["roc_auc"], "top10_capture": r["top10_capture"],
                     "diff_vs_hand_gbm": r.get("diff_vs_base"), "temporal_pr_auc": temporal[name]})
    pd.DataFrame(rows).to_csv(OUT / "results_table.csv", index=False, float_format="%.3f")
    pd.DataFrame({"account_id": ids, "bad": y, **{k: v.mean(0) for k, v in P.items()}}).to_csv(
        OUT / "oof_scores.csv", index=False, float_format="%.4f")
    print(json.dumps(meta, indent=2))
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
