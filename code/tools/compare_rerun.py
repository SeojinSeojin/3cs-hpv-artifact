#!/usr/bin/env python3
"""compare_rerun.py: does a rerun reproduce the paper's model scores?

    python code/tools/compare_rerun.py --old results --new results_rerun

For every model, compares the scores the rerun wrote with the original ones
(relevance, labelled set, corpus) and prints the largest absolute difference.
Differences around 1e-3 or less are GPU noise; larger ones mean a different
model revision. Also prints the rerun's timing.tsv.
"""
import argparse
import glob
import os

import pandas as pd

# file pattern, key columns, score columns
CHECKS = [
    ("relevance/labelled/gold_*.csv",  ["entry_id"], ["p"]),
    ("relevance/corpus/corpus_*.csv",  ["entry_id"], ["p"]),
    ("llm/predictions.csv",            ["source_row", "axis", "method", "model"], ["score"]),
    ("corpus/corpus_*.csv",            ["item_id"], ["p_confidence", "p_complacency"]),
]


def compare(a, b, keys, cols):
    m = a.merge(b, on=keys, suffixes=("_old", "_new"))
    out = []
    for c in cols:
        if f"{c}_old" not in m:
            continue
        d = (m[f"{c}_old"] - m[f"{c}_new"]).abs().dropna()
        out.append(f"{c}: n={len(d)}/{len(a)}  max|diff|={d.max():.2e}  "
                   f"share>1e-3={(d > 1e-3).mean():.1%}")
    return "; ".join(out) or "no common score columns"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results")
    ap.add_argument("--new", default="results_rerun")
    a = ap.parse_args()
    for pat, keys, cols in CHECKS:
        for new in sorted(glob.glob(os.path.join(a.new, pat))):
            old = os.path.join(a.old, os.path.relpath(new, a.new))
            name = os.path.relpath(new, a.new)
            if not os.path.exists(old):
                print(f"{name}: no original to compare")
                continue
            o, n = pd.read_csv(old), pd.read_csv(new)
            if "predictions" in name:   # one file for all models: report each
                for mdl in sorted(n.model.unique()):
                    print(f"{name} [{mdl}]: "
                          f"{compare(o[o.model == mdl], n[n.model == mdl], keys, cols)}")
            else:
                print(f"{name}: {compare(o, n, keys, cols)}")
    t = os.path.join(a.new, "timing.tsv")
    if os.path.exists(t):
        df = pd.read_csv(t, sep="\t")
        print("\nwall time per step (minutes):")
        print((df.assign(minutes=(df.seconds / 60).round(1))
                 [["step", "minutes", "gpu"]]).to_string(index=False))
        print(f"total: {df.seconds.sum() / 3600:.2f} h")


if __name__ == "__main__":
    main()
