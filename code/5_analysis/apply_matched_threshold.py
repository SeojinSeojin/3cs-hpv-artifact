#!/usr/bin/env python3
"""
apply_matched_threshold.py - re-threshold corpus predictions so each model's
predicted positive rate on the labelled set equals the true rate.

The F1-optimal cut spreads the four models' corpus prevalence 21-44%; the
matched cut brings them within a few points. Thresholds come from the
labelled-set run (M1_definition scores); the corpus keeps its p_* scores and
gets new pred_* / hesitant columns.

USAGE
  python apply_matched_threshold.py --entries results/entries.csv \
      --preds results/llm/predictions.csv --out results/entries_matched.csv
"""
import argparse

import numpy as np
import pandas as pd

AXES = ["confidence", "complacency"]
short = lambda m: str(m).split("/")[-1]


def read_any(p, **kw):
    for enc in ("utf-8", "utf-8-sig", "cp1252", "mac-roman", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc, **kw)
        except UnicodeDecodeError:
            pass
    raise ValueError(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="results/entries.csv")
    ap.add_argument("--preds", default="results/llm/predictions.csv")
    ap.add_argument("--method", default="M1_definition")
    ap.add_argument("--out", default="results/entries_matched.csv")
    args = ap.parse_args()

    e = read_any(args.entries, low_memory=False)
    p = read_any(args.preds)
    p = p[p.method == args.method].copy()
    p["model"] = p.model.map(short)
    thr = {}
    for (ax, m), g in p.groupby(["axis", "model"]):
        if ax in AXES:
            g = g.drop_duplicates("source_row")
            thr[(ax, m)] = float(np.quantile(g.score.astype(float), 1 - g.gold.astype(int).mean()))

    rows = []
    for m in sorted(e.model.unique()):
        sel = e.model == m
        for ax in AXES:
            key = (ax, short(m))
            if key not in thr:
                raise SystemExit(f"no matched threshold for {key}; models in preds: {sorted(p.model.unique())}")
            old = e.loc[sel, f"pred_{ax}"].mean()
            e.loc[sel, f"pred_{ax}"] = (e.loc[sel, f"p_{ax}"] > thr[key]).astype(int)
            rows.append(dict(model=short(m), axis=ax, threshold=thr[key],
                             f1_rate=old, matched_rate=e.loc[sel, f"pred_{ax}"].mean()))
    e["hesitant"] = e[[f"pred_{a}" for a in AXES]].max(axis=1)
    e.to_csv(args.out, index=False)
    t = pd.DataFrame(rows)
    t.to_csv(args.out.replace(".csv", "_thresholds.csv"), index=False)
    print("corpus rate, F1 threshold -> matched threshold")
    print(t.pivot(index="model", columns="axis", values=["f1_rate", "matched_rate"]).round(3).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
