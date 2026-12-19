import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "trans.asc").exists(), reason="run ./fetch_data.sh first")


@pytest.fixture(scope="module")
def data():
    from data import load
    return load()


def test_labels(data):
    _, loans, _, _ = data
    assert len(loans) == 682
    assert loans["bad"].sum() == 76
    assert loans["account_id"].is_unique


def test_cutoff_drops_every_post_loan_event(data):
    from data import pre_loan, loan_accounts_only
    trans, loans, _, _ = data
    ref = loans.set_index("account_id")["date"]
    for t in (pre_loan(trans, loans), loan_accounts_only(trans, loans)):
        lt = t[t["account_id"].isin(ref.index)]
        assert (lt["date"] < lt["account_id"].map(ref)).all()
    # the leaky view really does contain loan repayments (UVER) after the cutoff
    leak = loan_accounts_only(trans, loans, leaky=True)
    assert (leak["k_symbol"] == "UVER").sum() > 0
    assert (loan_accounts_only(trans, loans)["k_symbol"] == "UVER").sum() == 0


def test_hand_features_ignore_future_events(data):
    from data import loan_accounts_only
    from features import hand_features
    trans, loans, acct, dist = data
    base = hand_features(loan_accounts_only(trans, loans), loans, acct, dist)
    t2 = trans.copy()
    ref = t2["account_id"].map(loans.set_index("account_id")["date"])
    after = ref.notna() & (t2["date"] >= ref)
    t2.loc[after, "balance"] = -1e7  # poison every post-loan row
    t2.loc[after, "k_symbol"] = "SANKC. UROK"
    again = hand_features(loan_accounts_only(t2, loans), loans, acct, dist)
    pd.testing.assert_frame_equal(base, again)


def test_sequences_stop_at_cutoff(data):
    from data import pre_loan
    from events import tokenize
    from encoder import build_arrays
    trans, loans, _, _ = data
    t = pre_loan(trans, loans)
    tok, _ = tokenize(t)
    vocab = {k: i + 1 for i, k in enumerate(sorted(tok["kind"].unique()))}
    seqs = build_arrays(tok, vocab)
    counts = t.groupby("account_id").size()
    for aid in loans["account_id"].values[:100]:
        assert seqs[aid].shape[1] == counts[aid]


def test_bootstrap_summary_shapes():
    from evaluate import summarize
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    P = rng.random((3, 300)) + y * 0.5
    s = summarize(y, P, P[::-1], n_boot=200)
    assert 0 <= s["pr_auc_ci"][0] <= s["pr_auc_ci"][1] <= 1
    assert 0 <= s["pr_auc"] <= 1
    assert "diff_ci" in s


def test_results_written():
    import json
    m = json.load(open(ROOT / "results" / "metrics.json"))
    assert m["meta"]["n_loans"] == 682
    assert m["cv"]["LEAKY_hand_gbm"]["pr_auc"] > m["cv"]["hand_gbm"]["pr_auc"]
