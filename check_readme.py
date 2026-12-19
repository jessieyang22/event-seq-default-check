"""Fails if any decimal number in README.md is not a value the code wrote to
results/metrics.json (rounded to 3 places), or if a README table row does not
match results/results_table.csv."""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def metric_values(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            metric_values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            metric_values(v, out)
    elif isinstance(obj, (int, float)):
        out.add(f"{obj:.3f}")
        out.add(f"{abs(obj):.3f}")
        out.add(str(obj))
    return out


def main():
    readme = (ROOT / "README.md").read_text()
    m = json.load(open(ROOT / "results" / "metrics.json"))
    allowed = metric_values(m, set())
    # integers and percentages tied to metrics.json
    meta = m["meta"]
    ints = {str(v) for v in meta.values() if isinstance(v, int)}
    ints |= {f"{v:,}" for v in meta.values() if isinstance(v, int)}
    bad = []
    for num in re.findall(r"(?<![\w.])[-+]?\d\.\d{3}(?![\d])", readme):
        if num.lstrip("+-") not in allowed:
            bad.append(num)
    for tag in re.findall(r"<!--n:([\w]+)-->([\d,]+)", readme):
        key, val = tag
        if f"{meta[key]:,}" != val and str(meta[key]) != val:
            bad.append(f"{key}={val} (metrics says {meta[key]})")
    # table rows
    rows = list(csv.DictReader(open(ROOT / "results" / "results_table.csv")))
    for r in rows:
        cells = [r["model"], r["pr_auc"], f"{r['ci_lo']} to {r['ci_hi']}", r["roc_auc"],
                 r["top10_capture"], r["diff_vs_hand_gbm"] or "base", r["temporal_pr_auc"]]
        line = "| " + " | ".join(cells) + " |"
        if line not in readme:
            bad.append(f"table row missing or different: {line}")
    if bad:
        print("FAIL")
        for b in bad:
            print("  ", b)
        sys.exit(1)
    n_dec = len(re.findall(r"(?<![\w.])[-+]?\d\.\d{3}(?![\d])", readme))
    print(f"PASS: {n_dec} decimals and {len(rows)} table rows in README match results/")


if __name__ == "__main__":
    main()
