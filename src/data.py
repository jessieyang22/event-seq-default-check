"""Load the Berka files, build loan labels, and apply the point-in-time cutoff."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def yymmdd(s):
    s = s.astype(int).astype(str).str.zfill(6)
    return pd.to_datetime("19" + s, format="%Y%m%d")


def load():
    trans = pd.read_csv(DATA / "trans.asc", sep=";", low_memory=False)
    loans = pd.read_csv(DATA / "loan.asc", sep=";")
    acct = pd.read_csv(DATA / "account.asc", sep=";")
    dist = pd.read_csv(DATA / "district.asc", sep=";")
    trans["date"] = yymmdd(trans["date"])
    loans["date"] = yymmdd(loans["date"])
    acct["date"] = yymmdd(acct["date"])
    for c in ["type", "operation", "k_symbol"]:
        trans[c] = trans[c].fillna("NA").astype(str).str.strip().replace("", "NA")
    trans = trans.sort_values(["account_id", "date", "trans_id"]).reset_index(drop=True)
    # status B (finished, not paid) and D (running, in debt) are bad
    loans["bad"] = loans["status"].isin(["B", "D"]).astype(int)
    return trans, loans, acct, dist


def cutoff_map(loans):
    """account_id -> loan date. Each account has at most one loan."""
    assert loans["account_id"].is_unique
    return dict(zip(loans["account_id"], loans["date"]))


def pre_loan(trans, loans):
    """Only transactions dated strictly before the account's loan date.
    Accounts without a loan keep their whole history (they are unlabeled)."""
    cut = trans["account_id"].map(cutoff_map(loans))
    keep = cut.isna() | (trans["date"] < cut)
    return trans[keep].copy()


def loan_accounts_only(trans, loans, leaky=False):
    """Transactions of loan accounts. leaky=True keeps everything, including
    events after the loan was granted (the mistake the leak test shows)."""
    t = trans[trans["account_id"].isin(loans["account_id"])]
    if leaky:
        return t.copy()
    cut = t["account_id"].map(cutoff_map(loans))
    return t[t["date"] < cut].copy()
