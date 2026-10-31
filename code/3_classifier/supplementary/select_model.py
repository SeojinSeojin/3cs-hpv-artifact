#!/usr/bin/env python3
"""
select_model.py — compare (model, method) cells on criteria that match what
the classifier is actually for, instead of on whichever metric looks best.

The deployment task is estimating a PREVALENCE per period, not judging
individual posts. So the quantity that matters is how far the predicted
positive rate sits from the true one -- a model can have a strong F1 and
still inflate every period's rate by the same amount, and a model with a
mediocre F1 whose errors cancel gives the right trend.

Five criteria, all computed on the labelled set, none of them chosen after
seeing which model wins:

  prev_bias     predicted positive rate minus true positive rate, at the
                out-of-fold threshold. Signed, so cancelling errors show up.
                This is the one that matches the task.
  brier         mean squared error of the probability itself. Threshold-free
                and does not care where the cut lands.
  auc           ranking quality, threshold-free.
  macro_f1      the usual number, at the out-of-fold threshold.
  period_gap    |AUC(Pre) - AUC(Post)|. If the point is a trend over time, a
                model that is stronger in one period than another distorts
                the trend by itself, however good its average is.

USAGE
    python select_model.py results/llm --gold gold_merged.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_hesitancy import prf

AXES = ["confidence", "complacency"]


def oof_threshold(y, s, folds=5, seeds=(42, 7, 1234)):
    """Threshold chosen inside training folds only."""
    best_per_seed = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        parts = np.array_split(idx, folds)
        thr = []
        for f in range(folds):
            tr = np.concatenate([parts[g] for g in range(folds) if g != f])
            cand = np.unique(np.quantile(s[tr], np.linspace(0.01, 0.99, 99)))
            b, bf = cand[0], -1.0
            for t in cand:
                v = prf(y[tr], (s[tr] > t).astype(int))["macro_f1"]
                if v > bf:
                    b, bf = t, v
            thr.append(b)
        best_per_seed.append(np.median(thr))
    return float(np.median(best_per_seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--gold", default="gold_merged.csv")
    ap.add_argument("--out", default="model_selection.csv")
    args = ap.parse_args()

    p = pd.read_csv(os.path.join(args.rundir, "predictions.csv"))

    # period, if the gold file carries one
    per = None
    if os.path.exists(args.gold):
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                g = pd.read_csv(args.gold, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        pcol = next((c for c in g.columns if c.lower() in
                     ("period", "pandemic", "time_label")), None)
        if pcol:
            per = g[pcol].astype(str).str.upper().str.replace("-", "_")

    rows = []
    for (ax, meth, mdl), d in p.groupby(["axis", "method", "model"]):
        if ax not in AXES:
            continue
        d = d.drop_duplicates("source_row").sort_values("source_row")
        y = d["gold"].to_numpy().astype(int)
        s = d["score"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue

        thr = oof_threshold(y, s)
        pred = (s > thr).astype(int)
        m = prf(y, pred)

        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, s)
        brier = float(np.mean((s - y) ** 2))
        bias = float(pred.mean() - y.mean())

        gap = np.nan
        if per is not None:
            pv = per.reindex(d["source_row"]).to_numpy()
            aucs = {}
            for tag in ("PRE_COVID", "POST_COVID"):
                sel = pv == tag
                if sel.sum() > 30 and len(np.unique(y[sel])) > 1:
                    aucs[tag] = roc_auc_score(y[sel], s[sel])
            if len(aucs) == 2:
                gap = abs(aucs["PRE_COVID"] - aucs["POST_COVID"])

        rows.append(dict(axis=ax, method=meth, model=mdl.split("/")[-1],
                         n=len(y), threshold=thr, prev_bias=bias,
                         abs_prev_bias=abs(bias), brier=brier, auc=auc,
                         macro_f1=m["macro_f1"], period_gap=gap))

    r = pd.DataFrame(rows)
    r.to_csv(args.out, index=False)

    for ax in AXES:
        s = r[r.axis == ax].copy()
        if not len(s):
            continue
        print(f"\n{'=' * 78}\n{ax}  (true positive rate "
              f"{p[(p.axis == ax)].drop_duplicates('source_row').gold.mean():.1%})\n{'=' * 78}")
        s = s.sort_values("abs_prev_bias")
        print(s[["method", "model", "prev_bias", "brier", "auc", "macro_f1",
                 "period_gap", "threshold"]].round(3).to_string(index=False))
        print("\n  각 기준 1위:")
        for crit, asc in [("abs_prev_bias", True), ("brier", True),
                          ("auc", False), ("macro_f1", False),
                          ("period_gap", True)]:
            t = s.dropna(subset=[crit]).sort_values(crit, ascending=asc)
            if len(t):
                w = t.iloc[0]
                print(f"    {crit:<14} {w['method']} / {w['model']} "
                      f"({w[crit]:+.3f})")

    print(f"\nwrote {args.out}")
    print("\n  If different criteria pick different cells, that is the answer:")
    print("  no cell is best, and the honest move is to report all of them")
    print("  rather than to justify one.")


if __name__ == "__main__":
    main()
