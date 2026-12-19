"""Hand-built aggregate features, the kind a tree model at a lender uses."""
import numpy as np
import pandas as pd


def hand_features(t, loans, acct, dist):
    """t must already be cut (or deliberately leaky). One row per loan."""
    ref = loans.set_index("account_id")["date"]
    t = t.copy()
    t["ref"] = t["account_id"].map(ref)
    t["days_before"] = (t["ref"] - t["date"]).dt.days
    t["signed"] = np.where(t["type"] == "PRIJEM", t["amount"], -t["amount"])
    g = t.groupby("account_id")
    f = pd.DataFrame(index=loans["account_id"])
    f["n_trans"] = g.size()
    f["bal_mean"] = g["balance"].mean()
    f["bal_min"] = g["balance"].min()
    f["bal_std"] = g["balance"].std()
    f["bal_last"] = g["balance"].last()
    f["n_neg_bal"] = g["balance"].apply(lambda s: (s < 0).sum())
    f["n_sanction"] = g["k_symbol"].apply(lambda s: (s == "SANKC. UROK").sum())
    f["n_card"] = g["operation"].apply(lambda s: (s == "VYBER KARTOU").sum())
    months = g["date"].agg(lambda s: max((s.max() - s.min()).days / 30.4, 1.0))
    f["credit_per_month"] = t[t["type"] == "PRIJEM"].groupby("account_id")["amount"].sum() / months
    f["debit_per_month"] = t[t["type"] != "PRIJEM"].groupby("account_id")["amount"].sum() / months
    f["n_pension"] = g["k_symbol"].apply(lambda s: (s == "DUCHOD").sum())
    r = t[t["days_before"] <= 90].groupby("account_id")
    f["n_trans_90d"] = r.size()
    f["bal_min_90d"] = r["balance"].min()
    f["net_flow_90d"] = r["signed"].sum()
    f = f.fillna(0.0)
    L = loans.set_index("account_id")
    f["amount"] = L["amount"]
    f["duration"] = L["duration"]
    f["payments"] = L["payments"]
    f["pay_to_income"] = L["payments"] / f["credit_per_month"].replace(0, np.nan)
    f["pay_to_income"] = f["pay_to_income"].fillna(f["pay_to_income"].max())
    a = acct.set_index("account_id")
    f["acct_age_days"] = (L["date"] - a.loc[f.index, "date"]).dt.days
    f["freq_monthly"] = (a.loc[f.index, "frequency"] == "POPLATEK MESICNE").astype(int)
    d = dist.set_index("A1")
    did = a.loc[f.index, "district_id"]
    f["dist_salary"] = d.loc[did, "A11"].values
    f["dist_unemp96"] = pd.to_numeric(d.loc[did, "A13"], errors="coerce").fillna(0).values
    return f.astype(float)
