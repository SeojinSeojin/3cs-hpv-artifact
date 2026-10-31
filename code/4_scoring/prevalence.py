#!/usr/bin/env python3
"""
prevalence.py — three ways to turn model scores into a prevalence, compared.

The F1-optimal threshold is the wrong tool for this job. F1 balances precision
against recall; it does not try to make the predicted positive rate match the
true one. On the labelled set the four models land between 33.6% and 48.8%
against a true 47.7%, and on the corpus they spread from 21% to 44%. The
spread is not a disagreement about which posts are hesitant (AUC is 0.90+ for
all four) but about where each model draws its line.

Three estimators, all using the same cached scores:

  raw         threshold chosen to maximise macro-F1 out-of-fold. What the
              current corpus reports use.
  matched     threshold chosen so the predicted positive rate EQUALS the true
              positive rate on the labelled set. Puts every model at the same
              starting point. Assumes the corpus has the same positive rate as
              the labelled set, which it almost certainly does not.
  rogan       Rogan-Gladen: keep the F1 threshold, measure sensitivity and
              specificity on the labelled set, and invert them out of the
              corpus count:
                  true = (apparent + Sp - 1) / (Se + Sp - 1)
              Standard in epidemiology for an imperfect test. Assumes Se and
              Sp carry over from the labelled set to the corpus unchanged.

Neither correction can be verified from the data alone; both are reported so
the assumptions are visible rather than buried in one number.

USAGE
    python prevalence.py --preds results/llm/predictions.csv --corpus-glob 'corpus_*.csv'
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

AXES = ["confidence", "complacency"]
METHOD = "M1_definition"
PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]


def read_any(path):
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def se_sp(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    pos, neg = y == 1, y == 0
    se = pred[pos].mean() if pos.any() else np.nan
    sp = (1 - pred[neg]).mean() if neg.any() else np.nan
    return float(se), float(sp)


def rogan_gladen(apparent, se, sp):
    """Invert an imperfect test. Returns NaN when Se+Sp<=1 (the test carries
    no information) and clips to [0,1] when the correction overshoots, which
    happens when the apparent rate sits outside the achievable range."""
    denom = se + sp - 1
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    return float(np.clip((apparent + sp - 1) / denom, 0.0, 1.0))


def matched_threshold(y, score):
    """Threshold at which the predicted positive rate equals the true one."""
    y = np.asarray(y).astype(int)
    return float(np.quantile(np.asarray(score, dtype=float), 1 - y.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/llm/predictions.csv")
    ap.add_argument("--corpus-glob", default="corpus_*.csv")
    ap.add_argument("--out", default="prevalence_comparison.csv")
    args = ap.parse_args()

    p = read_any(args.preds)
    p = p[p["method"] == METHOD]

    # labelled-set diagnostics per (axis, model)
    diag = {}
    for (ax, mdl), g in p.groupby(["axis", "model"]):
        if ax not in AXES:
            continue
        g = g.drop_duplicates("source_row")
        y = g["gold"].to_numpy().astype(int)
        s = g["score"].to_numpy(dtype=float)
        pred = g["pred"].to_numpy().astype(int)
        se, sp = se_sp(y, pred)
        diag[(ax, mdl.split("/")[-1])] = dict(
            true_rate=float(y.mean()), pred_rate=float(pred.mean()),
            se=se, sp=sp, matched_thr=matched_threshold(y, s), n=len(y))

    print("labelled set")
    print(f"{'axis':<12}{'model':<22}{'true':>7}{'pred':>7}{'Se':>7}{'Sp':>7}"
          f"{'matched thr':>13}")
    for (ax, m), d in sorted(diag.items()):
        print(f"{ax:<12}{m:<22}{d['true_rate']:>7.3f}{d['pred_rate']:>7.3f}"
              f"{d['se']:>7.3f}{d['sp']:>7.3f}{d['matched_thr']:>13.3f}")

    # corpus
    rows = []
    for f in sorted(glob.glob(args.corpus_glob)):
        c = read_any(f)
        model = re.sub(r"^corpus_|\.csv$", "", os.path.basename(f))
        if "period" not in c.columns:
            continue
        for ax in AXES:
            pcol, scol = f"pred_{ax}", f"p_{ax}"
            if pcol not in c.columns:
                continue
            d = diag.get((ax, model))
            for per in PERIODS:
                g = c[c["period"] == per]
                if not len(g):
                    continue
                raw = float(g[pcol].mean())
                rec = dict(model=model, axis=ax, period=per, n=len(g), raw=raw)
                if d:
                    rec["matched"] = float(
                        (g[scol] > d["matched_thr"]).mean())
                    rec["rogan"] = rogan_gladen(raw, d["se"], d["sp"])
                rows.append(rec)

    if not rows:
        print(f"\nno corpus files matched {args.corpus_glob}")
        return
    r = pd.DataFrame(rows)
    r.to_csv(args.out, index=False)

    for ax in AXES:
        s = r[r.axis == ax]
        if not len(s):
            continue
        print(f"\n{'=' * 70}\n{ax}\n{'=' * 70}")
        for est in ["raw", "matched", "rogan"]:
            if est not in s:
                continue
            t = s.pivot_table(index="model", columns="period", values=est)
            cols = [c for c in PERIODS if c in t.columns]
            t = t[cols]
            spread = (t.max() - t.min()).mean()
            print(f"\n  {est}  (mean spread across models: {spread:.1%})")
            print((t * 100).round(1).to_string())

    print(f"\nwrote {args.out}")
    print("\n  'spread' is the average gap between the highest and lowest")
    print("  model in a period. Smaller means the four models agree more on")
    print("  the level, not just on the direction.")


if __name__ == "__main__":
    main()