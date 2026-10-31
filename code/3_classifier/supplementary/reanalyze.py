#!/usr/bin/env python3
"""
reanalyze.py — re-score a finished run from its cache. No GPU, no re-scoring.

WHY THIS EXISTS
---------------
The first analysis compared M1 (3 conditions) and M2 (15) using pooled scores
(max, noisy-OR) and macro-F1 at each method's native OR operating point. Both
comparisons are contaminated by condition COUNT:

  * Pooling.  max and noisy-OR are both order statistics over k draws. When
    most conditions are irrelevant to a given post - which is exactly M2's
    situation, since a post about cost does not engage the safety facets -
    the irrelevant conditions contribute noise that accumulates with k.
    Simulation with IDENTICAL per-condition quality and only 2 relevant
    conditions per post:

        k=3   AUC max 0.938   noisy-OR 0.950
        k=15  AUC max 0.863   noisy-OR 0.830

    a drop of 0.08-0.12 caused by nothing but testing more conditions. The
    observed M1_naive-vs-M2 gap was 0.045, i.e. smaller than the artifact.
    "noisy-OR is count-fair" was wrong.

  * Operating point.  M1_naive sits at P=0.81/R=0.51 and M2 at P=0.68/R=0.75.
    Comparing macro-F1 across two very different points on a P/R curve does
    not compare the curves.

This script fixes both:

  count_matched      Subsample M2's facets to k=3 (many random draws) and
                     compare against M1_naive's 3. Same k, so any remaining
                     difference is attributable to the prompts.
  matched_operating  Sweep each method's score to the SAME predicted-positive
                     rate, then compare precision. Same budget of positive
                     predictions, so the P/R trade cancels.
  per_c_oracle       M2 restricted to the facets of one C, vs M1_naive's
                     single hypothesis for that C. 4-or-5 vs 1 is still not
                     matched, but it isolates where decomposition acts.

USAGE
    python reanalyze.py results/nli
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from hesitancy_prompts import CS, conditions
from run_hesitancy import prf, ranking
from cache_utils import (load_cache, load_manifest, resolve_tag, rebuild,
                         diagnose)


def at_rate(score, rate):
    """Predictions thresholded to hit a given predicted-positive rate."""
    if rate <= 0:
        return np.zeros(len(score), dtype=int)
    t = np.quantile(score, 1.0 - min(rate, 1.0))
    return (score > t).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir", help="e.g. results/nli")
    ap.add_argument("--draws", type=int, default=200,
                    help="random 3-facet subsets drawn from M2")
    ap.add_argument("--k", type=int, default=3,
                    help="condition count to match M2 down to")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None,
                    help="scorer cache tag. Omit it: read from the run "
                         "manifest, or discovered by probing the cache.")
    args = ap.parse_args()

    cpath = os.path.join(args.rundir, "cache", "scores.json")
    ppath = os.path.join(args.rundir, "predictions.csv")
    for p in (cpath, ppath):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
    cache = load_cache(args.rundir)
    manifest = load_manifest(args.rundir)
    preds = pd.read_csv(ppath)
    print(f"cache: {len(cache)} entries   predictions: {len(preds)} rows\n")

    cells = preds[["mode", "model"]].drop_duplicates().values.tolist()
    rng = np.random.default_rng(args.seed)
    rows, opr = [], []

    for mode, model in cells:
        sub = preds[(preds["mode"] == mode) & (preds["model"] == model)
                    & (preds["method"] == "M2_facets")]
        if not len(sub):
            continue
        texts = sub["text"].astype(str).tolist()
        y = sub["gold"].to_numpy()

        print(f"\n  resolving cache for {mode} / {model}")
        tag, hr = resolve_tag(cache, model, mode, texts, manifest, args.tag)
        if hr == 0:
            print("    no cached scores for this cell under any tag")
            continue

        ref = {}
        for meth in ("M1_naive", "M1_definition"):
            _, P, F = rebuild(cache, model, mode, meth, texts, tag)
            if np.isnan(P).all():
                continue
            ref[meth] = (P, F)
        conds2, P2, F2 = rebuild(cache, model, mode, "M2_facets", texts, tag)
        if np.isnan(P2).all():
            print(f"  [{mode}/{model}] M2 not in cache, skipping")
            continue

        # ---------------------------------------------- count-matched M2
        aucs, f1s = [], []
        for _ in range(args.draws):
            idx = rng.choice(P2.shape[1], size=args.k, replace=False)
            aucs.append(ranking(y, P2[:, idx].max(axis=1))["roc_auc"])
            f1s.append(prf(y, F2[:, idx].any(axis=1).astype(int))["macro_f1"])
        row = dict(mode=mode, model=model.split("/")[-1],
                   M2_full_auc=ranking(y, P2.max(axis=1))["roc_auc"],
                   M2_full_f1=prf(y, F2.any(axis=1).astype(int))["macro_f1"],
                   M2_at_k_auc=float(np.mean(aucs)),
                   M2_at_k_auc_sd=float(np.std(aucs)),
                   M2_at_k_f1=float(np.mean(f1s)))
        if "M1_naive" in ref:
            Pa, Fa = ref["M1_naive"]
            row["M1n_auc"] = ranking(y, Pa.max(axis=1))["roc_auc"]
            row["M1n_f1"] = prf(y, Fa.any(axis=1).astype(int))["macro_f1"]
            row["auc_delta_matched"] = row["M2_at_k_auc"] - row["M1n_auc"]
            # how many of the k-subset draws beat M1_naive outright
            row["frac_draws_beating_M1n"] = float(
                np.mean(np.asarray(aucs) > row["M1n_auc"]))
        rows.append(row)

        # ------------------------------------- matched operating point
        if "M1_naive" in ref:
            Pa, _ = ref["M1_naive"]
            for rate in (0.20, 0.30, 0.40, 0.50, 0.60):
                a = prf(y, at_rate(Pa.max(axis=1), rate))
                b = prf(y, at_rate(P2.max(axis=1), rate))
                opr.append(dict(mode=mode, model=model.split("/")[-1],
                                rate=rate,
                                M1n_precision=a["precision"],
                                M2_precision=b["precision"],
                                delta_precision=b["precision"] - a["precision"],
                                M1n_macro_f1=a["macro_f1"],
                                M2_macro_f1=b["macro_f1"],
                                delta_macro_f1=b["macro_f1"] - a["macro_f1"]))

    W = 78
    df = pd.DataFrame(rows)
    print("=" * W)
    print(f"COUNT-MATCHED: M2 subsampled to k={args.k} facets "
          f"({args.draws} random draws) vs M1_naive's 3")
    print("=" * W)
    show = [c for c in ["mode", "model", "M1n_auc", "M2_full_auc",
                        "M2_at_k_auc", "M2_at_k_auc_sd", "auc_delta_matched",
                        "frac_draws_beating_M1n"] if c in df.columns]
    print(df[show].round(3).to_string(index=False))
    if "auc_delta_matched" in df.columns:
        d = df["auc_delta_matched"]
        print(f"\n  mean count-matched AUC delta (M2@k - M1_naive): {d.mean():+.3f}")
        print(f"  M2 wins {int((d > 0).sum())}/{len(d)} cells when the "
              f"condition count is held equal")
        print(f"  full-15 penalty: {(df['M2_at_k_auc'] - df['M2_full_auc']).mean():+.3f} "
              f"AUC lost purely by testing 15 conditions instead of {args.k}")

    if opr:
        o = pd.DataFrame(opr)
        print("\n" + "=" * W)
        print("MATCHED OPERATING POINT: same predicted-positive rate")
        print("=" * W)
        g = o.groupby("rate")[["M1n_precision", "M2_precision",
                               "delta_precision", "delta_macro_f1"]].mean()
        print(g.round(3).to_string())
        print("\n  Positive delta_precision = M2 ranks true hesitancy higher "
              "when both methods are allowed the same number of positive "
              "predictions. This is the comparison the native OR rule cannot "
              "make, because the two methods choose different rates.")

    out = os.path.join(args.rundir, "reanalysis.csv")
    df.to_csv(out, index=False)
    if opr:
        pd.DataFrame(opr).to_csv(
            os.path.join(args.rundir, "reanalysis_operating_point.csv"),
            index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
