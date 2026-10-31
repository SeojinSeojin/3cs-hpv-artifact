#!/usr/bin/env python3
"""
aggregate.py — is the problem the PROMPTS or the AGGREGATION RULE?

THE OBSERVATION THAT MOTIVATES THIS
-----------------------------------
On the LLM run all three methods rank posts almost identically:

    method          AUC     macro-F1(OR)   macro-F1(tuned threshold, OOF)
    M1_naive        0.797       0.712              0.706
    M1_definition   0.805       0.702              0.735
    M2_facets       0.796       0.671              0.743

Same ranking quality, very different macro-F1, and the ORDER REVERSES once the
operating point is tuned out-of-fold. M2 is not worse at finding hesitancy. It
is worse at the specific rule "fire if ANY of 15 conditions fires", which puts
it at 78.8% predicted-positive against a 57.4% base rate.

So the OR rule is doing the damage, not the decomposition. This script swaps
the rule out and holds everything else fixed.

AGGREGATORS COMPARED (all evaluated with the same cross-validation)
-------------------------------------------------------------------
  or_native   fire if any condition fires. The current rule.
  k_of_n      fire if at least k conditions fire; k chosen inside training
              folds. One extra integer of capacity, no feature weighting.
  noisy_or_t  threshold the noisy-OR score; threshold chosen in training folds.
  logreg      logistic regression on the per-condition probability vector,
              5-fold CV. Lets the model learn that CONF.1 matters more than
              CONV.5, which OR cannot express.

WHY logreg IS THE INTERESTING ONE
---------------------------------
It is the count-fair information test. If M2's 15 facets genuinely carry more
signal than M1's 3 conditions, a learned combination over 15 features should
beat a learned combination over 3. If it does not, the extra facets are
redundant and the paper's claim should be about aggregation, not decomposition.
Comparing OR-over-15 against OR-over-3 cannot answer this, because OR's false
positive rate grows with the number of inputs by construction.

USAGE
    python aggregate.py results/llm
    python aggregate.py results/nli --tag ""
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from hesitancy_prompts import conditions, CS
from run_hesitancy import prf
from cache_utils import (load_cache, load_manifest, resolve_tag, rebuild,
                         diagnose)

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score
    HAVE_SK = True
except ImportError:
    HAVE_SK = False


def folds(y, k=5, seed=42):
    """Stratified train/test index pairs; falls back to a plain shuffle split
    when scikit-learn is unavailable."""
    if HAVE_SK:
        return list(StratifiedKFold(k, shuffle=True,
                                    random_state=seed).split(np.zeros(len(y)), y))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, k)
    return [(np.concatenate([parts[j] for j in range(k) if j != i]), parts[i])
            for i in range(k)]


def cv_predict(y, fit_predict, k=5, seeds=(42, 7, 1234)):
    """Out-of-fold predictions averaged over several fold assignments."""
    scores = []
    for seed in seeds:
        pred = np.zeros(len(y), dtype=int)
        prob = np.zeros(len(y), dtype=float)
        for tr, te in folds(y, k, seed):
            p, pr = fit_predict(tr, te)
            pred[te] = p
            prob[te] = pr
        scores.append((prf(y, pred), prob))
    m = {kk: float(np.mean([s[0][kk] for s in scores]))
         for kk in scores[0][0] if isinstance(scores[0][0][kk], float)}
    auc = float("nan")
    if HAVE_SK and len(np.unique(y)) > 1:
        auc = float(np.mean([roc_auc_score(y, s[1]) for s in scores]))
    m["cv_auc"] = auc
    m["macro_f1_sd"] = float(np.std([s[0]["macro_f1"] for s in scores]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--tag", default=None,
                    help="scorer cache tag. Omit it: the tag is read from the "
                         "run manifest, or discovered by probing the cache.")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    cpath = os.path.join(args.rundir, "cache", "scores.json")
    ppath = os.path.join(args.rundir, "predictions.csv")
    for p in (cpath, ppath):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")
    cache = load_cache(args.rundir)
    manifest = load_manifest(args.rundir)
    preds = pd.read_csv(ppath)

    if "axis" not in preds.columns:
        sys.exit("predictions.csv has no 'axis' column — it came from the old "
                 "post-level runner. Re-run the experiment.")

    rows = []
    for (axis, mode, model), g in preds.groupby(["axis", "mode", "model"]):
        base = g[g["method"] == "M2_facets"]
        if not len(base):
            base = g[g["method"] == "M1_naive"]
        texts = base["text"].astype(str).tolist()
        y = base["gold"].to_numpy()

        print(f"\n  resolving cache for {axis} / {mode} / {model}")
        tag, hr = resolve_tag(cache, model, mode, texts, manifest, args.tag)
        if hr == 0:
            print(f"    no cached scores found for this cell under any tag")
            continue

        for method in ("M1_naive", "M1_definition", "M2_facets"):
            conds, P, F = rebuild(cache, model, mode, method, texts, tag, axis)
            if np.isnan(P).all():
                continue
            P = np.nan_to_num(P)
            k_n = P.shape[1]
            common = dict(axis=axis, mode=mode, model=model.split("/")[-1],
                          method=method, n_conditions=k_n)

            # ---- or_native ---------------------------------------------
            m = prf(y, F.any(axis=1).astype(int))
            rows.append(dict(**common, aggregator="or_native",
                             macro_f1=m["macro_f1"], precision=m["precision"],
                             recall=m["recall"],
                             pred_positive_rate=m["pred_positive_rate"],
                             cv_auc=float("nan"), macro_f1_sd=0.0))

            # ---- k_of_n ------------------------------------------------
            counts = F.sum(axis=1)

            def kn(tr, te, counts=counts, k_n=k_n):
                best, bf = 1, -1.0
                for kk in range(1, k_n + 1):
                    v = prf(y[tr], (counts[tr] >= kk).astype(int))["macro_f1"]
                    if v > bf:
                        best, bf = kk, v
                return (counts[te] >= best).astype(int), counts[te] / max(k_n, 1)
            m = cv_predict(y, kn, args.folds)
            rows.append(dict(**common, aggregator="k_of_n", **{
                kk: m[kk] for kk in ("macro_f1", "precision", "recall",
                                     "pred_positive_rate", "cv_auc",
                                     "macro_f1_sd")}))

            # ---- noisy_or + tuned threshold ----------------------------
            no = 1.0 - np.prod(np.clip(1.0 - P, 1e-12, 1.0), axis=1)

            def nt(tr, te, no=no):
                cand = np.unique(np.quantile(no[tr], np.linspace(.02, .98, 60)))
                best, bf = cand[0], -1.0
                for t in cand:
                    v = prf(y[tr], (no[tr] > t).astype(int))["macro_f1"]
                    if v > bf:
                        best, bf = t, v
                return (no[te] > best).astype(int), no[te]
            m = cv_predict(y, nt, args.folds)
            rows.append(dict(**common, aggregator="noisy_or_t", **{
                kk: m[kk] for kk in ("macro_f1", "precision", "recall",
                                     "pred_positive_rate", "cv_auc",
                                     "macro_f1_sd")}))

            # ---- logistic regression on the condition vector -----------
            if HAVE_SK:
                def lr(tr, te, P=P):
                    clf = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=2000, C=1.0,
                                           class_weight="balanced"))
                    clf.fit(P[tr], y[tr])
                    return (clf.predict(P[te]).astype(int),
                            clf.predict_proba(P[te])[:, 1])
                m = cv_predict(y, lr, args.folds)
                rows.append(dict(**common, aggregator="logreg", **{
                    kk: m[kk] for kk in ("macro_f1", "precision", "recall",
                                         "pred_positive_rate", "cv_auc",
                                         "macro_f1_sd")}))

    if not rows:
        diagnose(cache, args.rundir, preds)
        sys.exit(1)
    df = pd.DataFrame(rows)
    W = 96
    print("=" * W)
    print("AGGREGATOR COMPARISON  (k_of_n / noisy_or_t / logreg are "
          "cross-validated, or_native is not)")
    print("=" * W)
    for (axis, mode, model), g in df.groupby(["axis", "mode", "model"]):
        print(f"\n--- {axis} | {mode} / {model} ---")
        piv = g.pivot_table(index="method", columns="aggregator",
                            values="macro_f1")
        order = [c for c in ["or_native", "k_of_n", "noisy_or_t", "logreg"]
                 if c in piv.columns]
        print(piv[order].round(3).to_string())

    print("\n" + "=" * W)
    print("DETAIL")
    print("=" * W)
    print(df[["axis", "mode", "model", "method", "n_conditions", "aggregator",
              "macro_f1", "macro_f1_sd", "precision", "recall",
              "pred_positive_rate", "cv_auc"]].round(3).to_string(index=False))

    if "logreg" in df["aggregator"].values:
        lg = df[df["aggregator"] == "logreg"]
        print("\n" + "=" * W)
        print("THE COUNT-FAIR INFORMATION TEST (logreg: same learned "
              "aggregator, different feature sets)")
        print("=" * W)
        print(lg.groupby(["axis", "method"])[["macro_f1", "cv_auc"]].mean()
              .round(3).to_string())
        print("\n  Read each axis separately. Convenience has 7 facets vs 4 "
              "for the other\n  two, so its count effect is largest.")
        print("\n  M2 above M1 here means the 15 facets really do carry more "
              "signal, and the OR rule was throwing it away.")
        print("  M2 level with M1 here means the facets are redundant and the "
              "finding is about aggregation, not decomposition.")

    out = os.path.join(args.rundir, "aggregator_comparison.csv")
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
