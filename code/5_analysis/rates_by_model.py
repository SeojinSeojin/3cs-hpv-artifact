#!/usr/bin/env python3
"""
rates_by_model.py - hesitancy rates by period for each model and the ensemble
(all entries; labelled entries keep their human labels; matched thresholds).

Crude rate with Wilson 95% CI and rate directly standardized to the pre-COVID
subreddit mix, for confidence, complacency and either dimension.

USAGE (from the artifact root)
  python code/5_analysis/rates_by_model.py --entries results/entries_matched.csv --out results/analysis/rates_by_model.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]
OUTCOMES = ["pred_confidence", "pred_complacency", "hesitant"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="results/entries_matched.csv")
    ap.add_argument("--out", default="results/analysis/rates_by_model.csv")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    e = pd.read_csv(args.entries, low_memory=False)
    rows = []
    for m in sorted(e.model.unique()):
        d = e[e.model == m]
        w = d[d.period == "PRE_COVID"].subreddit.value_counts(normalize=True)
        for col in OUTCOMES:
            r = dict(model=m, outcome=col)
            for p in PERIODS:
                g = d[d.period == p]
                k, n = g[col].sum(), len(g)
                lo, hi = wilson(k, n)
                rr = g.groupby("subreddit")[col].mean()
                cm = rr.index.intersection(w.index)
                r[f"{p} n"] = n
                r[f"{p} crude"] = f"{100*k/n:.1f} ({100*lo:.1f}-{100*hi:.1f})"
                r[f"{p} std"] = f"{100*(rr[cm]*w[cm]).sum()/w[cm].sum():.1f}"
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
