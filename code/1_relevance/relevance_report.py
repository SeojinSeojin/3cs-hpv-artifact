#!/usr/bin/env python3
"""
relevance_report.py - short markdown report of the relevance filter, written
for the annotator meeting. Recall first: the operating point keeps a target
share of relevant posts (default 95%) and reports what that costs.

For each run / model / prompt:
  precision, recall and F1, out of fold, at the threshold that keeps
  >= --target of relevant posts (threshold picked in training folds only).
Then error counts and a few examples per error type for the best cell.

USAGE
  python relevance_report.py --rundirs results/relevance_v3 results/relevance_v3_ctx
  python relevance_report.py --rundirs results/relevance_v2 --target 0.9
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def rates(y, pred):
    se = ((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
    sp = ((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return se, sp


def recall_threshold(y, s, target):
    """Highest threshold that still keeps >= target of the relevant posts."""
    pos = np.sort(s[y == 1])
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k]) if len(pos) else 0.5


def oof_recall_rule(y, s, target, seeds=(42, 7, 1234)):
    """Out-of-fold precision, recall, F1 with the recall-target threshold
    picked inside training folds only."""
    out = []
    for seed in seeds:
        pred = np.zeros(len(y), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s, y):
            t = recall_threshold(y[tr], s[tr], target)
            pred[te] = (s[te] >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        prec = tp / max(pred.sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append((prec, rec, f1))
    return np.mean(out, axis=0)


PROMPT_NAME = {"R1_naive": "short question", "R2_definition": "vaccine, with rules",
               "R3_hpv_broad": "anything about HPV", "R4_3cs_scope": "vaccine + HPV risk"}
run_name = lambda r: "post + parent comment" if r.endswith("ctx") else "post only"


def clip(t, n=280):
    t = re.sub(r"\s+", " ", str(t)).strip()
    return t if len(t) <= n else t[:n] + " ..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundirs", nargs="+", required=True)
    ap.add_argument("--target", type=float, default=0.95, help="share of relevant posts to keep")
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--out", default="relevance_report.md")
    args = ap.parse_args()

    gold = pd.read_csv(os.path.join(args.rundirs[0], "gold_used.csv"))
    gold["entry_id"] = gold["entry_id"].astype(str)
    frames = []
    for rd in args.rundirs:
        run = os.path.basename(os.path.normpath(rd))
        for f in sorted(glob.glob(os.path.join(rd, "gold*_*.csv"))):
            if not f.endswith("gold_used.csv"):
                frames.append(pd.read_csv(f).assign(run=run))
    S = pd.concat(frames, ignore_index=True)
    S["entry_id"] = S["entry_id"].astype(str)
    ens = (S.groupby(["run", "prompt", "entry_id"])
             .agg(p=("p", "mean"), relevant=("relevant", "first")).reset_index()
             .assign(model="ENSEMBLE"))
    A = pd.concat([S, ens], ignore_index=True)

    rows = []
    for (run, pr, m), g in A.groupby(["run", "prompt", "model"]):
        y, s = g.relevant.to_numpy().astype(int), g.p.to_numpy(float)
        thr = recall_threshold(y, s, args.target)
        prec, rec, f1 = oof_recall_rule(y, s, args.target)
        rows.append(dict(run=run, prompt=pr, model=m, threshold=thr,
                         precision=prec, recall=rec, f1=f1))
    R = pd.DataFrame(rows).sort_values(["f1", "precision"], ascending=False)
    table_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "relevance_report_table.csv")
    R.to_csv(table_path, index=False)
    best = R.iloc[0]

    # errors for the best cell, at its recall threshold
    g = A[(A.run == best.run) & (A.prompt == best.prompt) & (A.model == best.model)].merge(
        gold[["entry_id", "text"]], on="entry_id")
    g["pred"] = (g.p >= best.threshold).astype(int)
    miss = g[(g.relevant == 1) & (g.pred == 0)].sort_values("p")
    kept = g[(g.relevant == 0) & (g.pred == 1)].sort_values("p", ascending=False)

    show = R.head(12)
    md = [
        "# Relevance filter: results",
        "",
        f"Tested on {len(gold)} posts we already know the answer for: "
        f"{int(gold.relevant.sum())} relevant (from the 3Cs labelled set) and "
        f"{int((1 - gold.relevant).sum())} irrelevant (posts marked `i`).",
        "",
        "**How to read the scores** (0 to 1, higher is better)",
        "",
        "- **Recall**: of the posts that are truly relevant, how many the filter keeps. "
        "This is the one we care about most: a low recall means relevant posts are thrown away.",
        "- **Precision**: of the posts the filter keeps, how many are truly relevant. "
        "A low precision means irrelevant posts slip through.",
        "- **F1**: one number combining the two. It is high only when both are high.",
        "",
        f"The filter is tuned to keep at least {args.target:.0%} of relevant posts, "
        "and every score is measured on posts that were not used to tune it.",
        "",
        "## Results",
        "",
        "| model | question asked | text shown | precision | recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in show.iterrows():
        md.append(f"| {r.model} | {PROMPT_NAME.get(r.prompt, r.prompt)} | {run_name(r.run)} | "
                  f"{r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} |")
    md += [
        "",
        f"ENSEMBLE is the average of the {S.model.nunique()} models ({', '.join(sorted(S.model.unique()))}).",
        "",
        "## Recommended",
        "",
        f"**{best.model}, {PROMPT_NAME.get(best.prompt, best.prompt)}, {run_name(best.run)}** "
        f"(threshold {best.threshold:.3f}): precision {best.precision:.2f}, recall "
        f"{best.recall:.2f}, F1 {best.f1:.2f}.",
        "",
        "## Mistakes at this setting",
        "",
        f"- Relevant posts it throws away: {len(miss)}",
        f"- Irrelevant posts it keeps: {len(kept)}",
        "",
        "### Relevant posts it throws away",
        "",
    ]
    for _, r in miss.head(args.examples).iterrows():
        md.append(f"- `{r.entry_id}` (P={r.p:.2f}): {clip(r.text)}")
    md += ["", "### Irrelevant posts it keeps", ""]
    for _, r in kept.head(args.examples).iterrows():
        md.append(f"- `{r.entry_id}` (P={r.p:.2f}): {clip(r.text)}")
    md += ["", "## Criterion", "",
           "Relevant = about HPV in any way (infection, testing, warts, cancer, or the "
           "vaccine). Not relevant = HPV is not part of the topic.",
           "",
           "Full list of disagreements: `relevance_review.xlsx`.", ""]

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md[:len(md)]))
    print(f"\nwrote {args.out} and {table_path}")


if __name__ == "__main__":
    main()
