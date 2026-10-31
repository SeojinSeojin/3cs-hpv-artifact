#!/usr/bin/env python3
"""
ensemble.py — squeeze more out of what you ALREADY scored. No GPU.

The run produced, for every post, a probability from every condition under
every (mode, model). So far each cell was evaluated in isolation: one method,
one model, one mode. That throws away most of the information.

This script tries the combinations, all cross-validated, all from cache:

  single_best     the best individual (method, mode, model) cell.
                  The reference to beat.

  ens_models      average one method's score across models and modes.
                  Ensembling decorrelated backbones is the most reliable
                  free win in classification; three encoders that disagree
                  are worth more than the best one alone.

  stack_axis      logistic regression over ALL conditions for this axis -
                  naive + definition + every facet - each averaged across
                  models and modes first, so the feature count stays at
                  1+1+n_facets rather than exploding to 6x that.

  stack_crossaxis logistic regression over the conditions of ALL THREE axes.
                  Untested so far because each axis only ever saw its own
                  conditions. A post that trips the confidence facets may
                  well be more likely to show complacency too; if the axes
                  are correlated, borrowing across them is free signal.

WHAT THIS CANNOT FIX
--------------------
An ensemble raises the ceiling only if the errors are uncorrelated. If the
limit is label noise - and on convenience, with 17 negatives out of 177, it
probably is - every method here will plateau together and the answer is
better labels, not better modelling. Check ceiling before reading too much
into a +0.02.

USAGE
    python ensemble.py results/nli
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from hesitancy_prompts import CS, METHODS, conditions
from run_hesitancy import prf
from cache_utils import load_cache, load_manifest, resolve_tag, rebuild

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score
except ImportError:
    sys.exit("scikit-learn required: pip install scikit-learn")


def tuned_threshold_cv(y, score, k=5, seeds=(42, 7, 1234)):
    """Threshold picked inside training folds, applied out-of-fold."""
    out = []
    for seed in seeds:
        pred = np.zeros(len(y), dtype=int)
        for tr, te in StratifiedKFold(k, shuffle=True,
                                      random_state=seed).split(score, y):
            cand = np.unique(np.quantile(score[tr], np.linspace(.02, .98, 60)))
            best, bf = cand[0], -1.0
            for t in cand:
                v = prf(y[tr], (score[tr] > t).astype(int))["macro_f1"]
                if v > bf:
                    best, bf = t, v
            pred[te] = (score[te] > best).astype(int)
        out.append(prf(y, pred))
    return (float(np.mean([o["macro_f1"] for o in out])),
            float(np.std([o["macro_f1"] for o in out])),
            float(np.mean([o["precision"] for o in out])),
            float(np.mean([o["recall"] for o in out])))


def stack_cv(y, X, k=5, seeds=(42, 7, 1234), C=0.3):
    """Regularised logistic stack, out-of-fold. C is deliberately small: the
    feature count is close to the sample size on the smaller axes."""
    f1s, aucs, ps, rs = [], [], [], []
    for seed in seeds:
        pred = np.zeros(len(y), dtype=int)
        prob = np.zeros(len(y), dtype=float)
        for tr, te in StratifiedKFold(k, shuffle=True,
                                      random_state=seed).split(X, y):
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=3000, C=C,
                                                   class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te]).astype(int)
            prob[te] = clf.predict_proba(X[te])[:, 1]
        m = prf(y, pred)
        f1s.append(m["macro_f1"]); ps.append(m["precision"]); rs.append(m["recall"])
        if len(np.unique(y)) > 1:
            aucs.append(roc_auc_score(y, prob))
    return (float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(ps)),
            float(np.mean(rs)), float(np.mean(aucs)) if aucs else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--C", type=float, default=0.3)
    args = ap.parse_args()

    ppath = os.path.join(args.rundir, "predictions.csv")
    if not os.path.exists(ppath):
        sys.exit(f"missing {ppath}")
    preds = pd.read_csv(ppath)
    if "axis" not in preds.columns:
        sys.exit("predictions.csv has no 'axis' column — re-run the experiment.")
    cache = load_cache(args.rundir)
    manifest = load_manifest(args.rundir)

    cells = preds[["mode", "model"]].drop_duplicates().values.tolist()
    rows = []

    # ---- gather every axis's condition matrix, averaged over model x mode ----
    per_axis = {}
    for axis in preds["axis"].unique():
        g = preds[preds["axis"] == axis]
        anchor = g[g["method"] == "M2_facets"]
        if not len(anchor):
            anchor = g[g["method"] == "M1_naive"]
        # predictions.csv holds one row per (post x method x mode x model), so
        # the same post appears once per cell. Deduplicate to the post level
        # before building anything, or every count is inflated by the number
        # of cells and the CV folds leak the same post across splits.
        anchor = anchor.drop_duplicates(subset=["source_row"], keep="first")
        anchor = anchor.sort_values("source_row")
        texts = anchor["text"].astype(str).tolist()
        y = anchor["gold"].to_numpy()
        idx = anchor["source_row"].to_numpy()

        stacks = {m: [] for m in METHODS}     # method -> list over cells
        for mode, model in cells:
            tag, hr = resolve_tag(cache, model, mode, texts, manifest,
                                  args.tag, verbose=False)
            if hr == 0:
                continue
            for meth in METHODS:
                _, P, _ = rebuild(cache, model, mode, meth, texts, tag, axis)
                if not np.isnan(P).all():
                    stacks[meth].append(np.nan_to_num(P))
        per_axis[axis] = dict(y=y, idx=idx, stacks=stacks, n=len(y))
        print(f"  {axis}: n={len(y)} pos={y.mean():.1%}  "
              + "  ".join(f"{m}={len(v)} cells" for m, v in stacks.items()))

    for axis, D in per_axis.items():
        y, stacks = D["y"], D["stacks"]
        if len(np.unique(y)) < 2:
            continue

        # -------- single_best and ens_models, per method --------
        for meth, mats in stacks.items():
            if not mats:
                continue
            best = (-1, None)
            for M in mats:
                sc = 1 - np.prod(np.clip(1 - M, 1e-12, 1), axis=1)
                f1, sd, p, r = tuned_threshold_cv(y, sc)
                if f1 > best[0]:
                    best = (f1, (sd, p, r))
            rows.append(dict(axis=axis, method=meth, strategy="single_best",
                             n_features=mats[0].shape[1],
                             macro_f1=best[0], sd=best[1][0],
                             precision=best[1][1], recall=best[1][2]))

            # average the pooled score across model x mode
            scores = [1 - np.prod(np.clip(1 - M, 1e-12, 1), axis=1)
                      for M in mats]
            f1, sd, p, r = tuned_threshold_cv(y, np.mean(scores, axis=0))
            rows.append(dict(axis=axis, method=meth, strategy="ens_models",
                             n_features=len(mats), macro_f1=f1, sd=sd,
                             precision=p, recall=r))

        # -------- stack over this axis's conditions --------
        feats = []
        for meth, mats in stacks.items():
            if mats:
                feats.append(np.mean(mats, axis=0))   # mean over cells
        if feats:
            X = np.hstack(feats)
            f1, sd, p, r, auc = stack_cv(y, X, C=args.C)
            rows.append(dict(axis=axis, method="ALL", strategy="stack_axis",
                             n_features=X.shape[1], macro_f1=f1, sd=sd,
                             precision=p, recall=r, cv_auc=auc))

        # -------- stack over ALL axes' conditions --------
        blocks, ok = [], True
        for other, DO in per_axis.items():
            fo = [np.mean(v, axis=0) for v in DO["stacks"].values() if v]
            if not fo:
                ok = False
                break
            Xo = np.hstack(fo)
            # align other axis's rows onto this axis's posts
            pos = pd.Series(range(len(DO["idx"])), index=DO["idx"])
            take = pos.reindex(D["idx"])
            if take.isna().any():
                ok = False
                break
            blocks.append(Xo[take.to_numpy().astype(int)])
        if ok and blocks:
            X = np.hstack(blocks)
            f1, sd, p, r, auc = stack_cv(y, X, C=args.C)
            rows.append(dict(axis=axis, method="ALL",
                             strategy="stack_crossaxis",
                             n_features=X.shape[1], macro_f1=f1, sd=sd,
                             precision=p, recall=r, cv_auc=auc))
        elif not ok:
            print(f"  {axis}: cross-axis stack skipped "
                  f"(axes annotated on different post subsets)")

    df = pd.DataFrame(rows)
    W = 84
    print("\n" + "=" * W)
    print("ENSEMBLE / STACKING  (all cross-validated, tuned threshold)")
    print("=" * W)
    for axis, g in df.groupby("axis"):
        print(f"\n--- {axis} (n={per_axis[axis]['n']}, "
              f"pos={per_axis[axis]['y'].mean():.1%}) ---")
        print(g[["method", "strategy", "n_features", "macro_f1", "sd",
                 "precision", "recall"]].round(3).to_string(index=False))
        b = g.loc[g["macro_f1"].idxmax()]
        sb = g[g["strategy"] == "single_best"]["macro_f1"].max()
        print(f"  best: {b['strategy']} ({b['method']}) {b['macro_f1']:.3f}"
              f"   vs best single cell {sb:.3f}"
              f"   -> {b['macro_f1'] - sb:+.3f}")

    out = os.path.join(args.rundir, "ensemble.csv")
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")
    print("\n  A gain under ~0.02 here is within fold noise. If ensembling and")
    print("  stacking both fail to move an axis, the limit is the labels, not")
    print("  the model, and the next step is annotation quality.")


if __name__ == "__main__":
    main()
