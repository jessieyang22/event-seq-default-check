"""Turn each transaction into discrete event tokens."""
import numpy as np
import pandas as pd

AMT_BINS = 10
GAP_EDGES = [0, 1, 3, 7, 15, 31, 62]  # days since previous event
BAL_EDGES = [-1e9, 0, 5000, 15000, 30000, 50000, 80000]


def tokenize(t, amt_edges=None):
    """Adds columns kind (type|operation|k_symbol), amt_b, gap_b, bal_b.
    amt_edges are log-amount quantile edges, fit on the pretraining corpus."""
    t = t.copy()
    t["kind"] = t["type"] + "|" + t["operation"] + "|" + t["k_symbol"]
    la = np.log1p(t["amount"].clip(lower=0))
    if amt_edges is None:
        amt_edges = np.quantile(la, np.linspace(0, 1, AMT_BINS + 1)[1:-1])
    t["amt_b"] = np.searchsorted(amt_edges, la)
    gap = t.groupby("account_id")["date"].diff().dt.days.fillna(0)
    t["gap_b"] = np.searchsorted(GAP_EDGES, gap, side="right")
    t["bal_b"] = np.searchsorted(BAL_EDGES, t["balance"], side="right")
    return t, amt_edges


def text_docs(t):
    """One document per account, word = kind_amountbin (for the TF-IDF baseline)."""
    w = t["kind"].str.replace(" ", "_").str.replace("|", "_") + "_a" + t["amt_b"].astype(str)
    return w.groupby(t["account_id"]).apply(lambda s: " ".join(s))
