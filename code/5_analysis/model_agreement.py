#!/usr/bin/env python3
"""
model_agreement.py - agreement among the four models on the model-classified
entries (labelled entries, which keep their human labels, are left out).

Per outcome (confidence, complacency, either) and period: mean proportion of
agreeing model pairs, Fleiss' kappa and Gwet's AC1, with 95% bootstrap
confidence intervals (1,000 resamples of entries, seed 0). Also pairwise
proportion of agreement and Cohen's kappa for every pair of models.

USAGE (from the artifact root)
  python code/5_analysis/model_agreement.py --entries results/entries_matched.csv --outdir results/analysis
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd

OUTCOMES = ["pred_confidence", "pred_complacency", "hesitant"]
PERIODS = ["ALL", "PRE_COVID", "COVID", "POST_COVID"]


def stats(X):
    """Observed agreement, Fleiss' kappa and Gwet's AC1 for binary ratings (entries x raters)."""
    _, k = X.shape
    s = X.sum(1)
    pairs = k * (k - 1) / 2
    po = ((s * (s - 1) / 2 + (k - s) * (k - s - 1) / 2) / pairs).mean()
    p1 = X.mean()
    pe_f = p1 ** 2 + (1 - p1) ** 2
    pe_g = 2 * p1 * (1 - p1)
    return po, (po - pe_f) / (1 - pe_f), (po - pe_g) / (1 - pe_g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="results/entries_matched.csv")
    ap.add_argument("--outdir", default="results/analysis")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    e = pd.read_csv(args.entries, low_memory=False)
    e = e[(e.label_source == "model") & (e.model != "ENSEMBLE")]
    models = sorted(e.model.unique())
    rng = np.random.default_rng(args.seed)

    overall, pairwise = [], []
    for col in OUTCOMES:
        W = e.pivot_table(index="item_id", columns="model", values=col)
        per = e.drop_duplicates("item_id").set_index("item_id").period.reindex(W.index)
        for p in PERIODS:
            X = (W if p == "ALL" else W[per == p]).to_numpy()
            po, fk, ac = stats(X)
            bs = np.array([stats(X[rng.integers(0, len(X), len(X))]) for _ in range(args.reps)])
            lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
            overall.append(dict(outcome=col, period=p, n=len(X), observed_agreement=po,
                                fleiss_kappa=fk, fleiss_lo=lo[1], fleiss_hi=hi[1],
                                gwet_ac1=ac, ac1_lo=lo[2], ac1_hi=hi[2]))
        for a, b in combinations(models, 2):
            x, y = W[a].to_numpy(), W[b].to_numpy()
            po = (x == y).mean()
            pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
            pairwise.append(dict(outcome=col, model_a=a, model_b=b, agreement=po, cohen_kappa=(po - pe) / (1 - pe)))

    O, P = pd.DataFrame(overall).round(3), pd.DataFrame(pairwise).round(3)
    O.to_csv(os.path.join(args.outdir, "model_agreement.csv"), index=False)
    P.to_csv(os.path.join(args.outdir, "model_agreement_pairwise.csv"), index=False)
    pd.set_option("display.width", 200)
    print("=== agreement among the four models (Table 5) ===")
    print(O.to_string(index=False))
    print("\n=== pairwise agreement / Cohen's kappa (S6 Table) ===")
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
