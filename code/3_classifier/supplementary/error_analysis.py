#!/usr/bin/env python3
"""
error_analysis.py — WHICH posts does the detailed prompt fix, which does it
break, and WHICH facet is responsible?

The aggregate table says M2 is roughly a wash against M1_naive. That is not an
answer to "does decomposition help", it is an average over two opposite
effects cancelling. This script separates them.

FOUR BUCKETS, per (mode, model), comparing M1_naive with M2_facets on the
same posts:

  FIX_CATCH    gold=1, M1 said no, M2 said yes
               Decomposition found hesitancy the vague prompt missed.
               This is the evidence FOR the method.

  BREAK_FP     gold=0, M1 said no, M2 said yes
               Decomposition invented hesitancy that is not there.
               This is the cost of having 15 chances to fire.

  FIX_REJECT   gold=0, M1 said yes, M2 said no
               Decomposition correctly withheld where the vague prompt
               over-fired.

  BREAK_MISS   gold=1, M1 said yes, M2 said no
               The narrow facets were all too specific to match, so a post the
               vague prompt caught slipped through.

ATTRIBUTION
-----------
For every FIX_CATCH and BREAK_FP, the facets that fired are the cause. When
exactly one fired, that facet is solely responsible and gets full credit or
full blame. The per-facet table then gives:

    net = solely-responsible fixes - solely-responsible breaks

A facet with strongly positive net is a decomposition that earns its place.
A facet with negative net is one to cut. This is the concrete answer to
"what did the extra detail actually get right", and it is what to bring to a
supervision meeting rather than a macro-F1 delta.

USAGE
    python error_analysis.py results/nli
    python error_analysis.py results/nli --mode nli --model deberta-v3-large-zeroshot-v2.0
"""
import argparse
import os
import re
import sys

import pandas as pd

from hesitancy_prompts import conditions, FACETS, CS


def facet_lookup():
    """condition id -> (C, name, hypothesis text, source clause)."""
    out = {}
    for c in CS:
        for f in FACETS[c]:
            out[f["id"]] = dict(c=c, name=f["name"], text=f["nli"],
                                source=f["source"])
        for meth in ("M1_naive", "M1_definition"):
            for cond in conditions(meth, "nli", c):
                out[cond["id"]] = dict(c=cond["c"], name=cond["name"],
                                       text=cond["text"],
                                       source=cond["source"])
    return out


def fired_set(v):
    if not isinstance(v, str) or not v.strip():
        return []
    return [x for x in v.split("|") if x]


def clip(t, n=320):
    t = re.sub(r"\s+", " ", str(t)).strip()
    return t if len(t) <= n else t[:n] + " ..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--baseline", default="M1_naive",
                    choices=["M1_naive", "M1_definition"])
    ap.add_argument("--contrast", default="M2_facets")
    ap.add_argument("--mode", default=None, help="restrict to nli or absa")
    ap.add_argument("--model", default=None, help="substring match")
    ap.add_argument("--examples", type=int, default=6,
                    help="examples printed per bucket per cell")
    ap.add_argument("--out", default=None, help="markdown report path")
    args = ap.parse_args()

    ppath = os.path.join(args.rundir, "predictions.csv")
    if not os.path.exists(ppath):
        sys.exit(f"missing {ppath}")
    df = pd.read_csv(ppath)
    if args.mode:
        df = df[df["mode"] == args.mode]
    if args.model:
        df = df[df["model"].str.contains(args.model, regex=False)]
    if not len(df):
        sys.exit("no rows after filtering")

    FL = facet_lookup()
    md = ["# M1 vs M2 disagreement analysis",
          "",
          f"- run: `{args.rundir}`",
          f"- baseline: **{args.baseline}** (3 conditions)",
          f"- contrast: **{args.contrast}** (15 conditions)",
          ""]

    tallies, examples_all = [], []

    if "axis" not in df.columns:
        sys.exit("predictions.csv has no 'axis' column — re-run the experiment.")
    for (axis, mode, model), g in df.groupby(["axis", "mode", "model"]):
        a = g[g["method"] == args.baseline].set_index("source_row")
        b = g[g["method"] == args.contrast].set_index("source_row")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        y = a["gold"].to_numpy()
        pa = a["pred"].to_numpy()
        pb = b["pred"].to_numpy()

        buckets = {
            "FIX_CATCH":  (y == 1) & (pa == 0) & (pb == 1),
            "BREAK_FP":   (y == 0) & (pa == 0) & (pb == 1),
            "FIX_REJECT": (y == 0) & (pa == 1) & (pb == 0),
            "BREAK_MISS": (y == 1) & (pa == 1) & (pb == 0),
        }
        row = dict(axis=axis, mode=mode, model=model.split("/")[-1],
                   n=len(common),
                   agree=int(((pa == pb)).sum()),
                   **{k: int(v.sum()) for k, v in buckets.items()})
        row["net_fixes"] = (row["FIX_CATCH"] + row["FIX_REJECT"]
                            - row["BREAK_FP"] - row["BREAK_MISS"])
        tallies.append(row)

        # -------- per-facet attribution on the two firing buckets --------
        for bname, sign in (("FIX_CATCH", +1), ("BREAK_FP", -1)):
            sel = b[buckets[bname]]
            for sr, r in sel.iterrows():
                fs = fired_set(r.get("fired", ""))
                sole = len(fs) == 1
                for fid in fs:
                    examples_all.append(dict(
                        axis=axis, mode=mode, model=model.split("/")[-1],
                        bucket=bname,
                        sign=sign, source_row=sr, facet=fid,
                        c=FL.get(fid, {}).get("c", "?"),
                        sole=sole, text=r.get("text", "")))

    tal = pd.DataFrame(tallies)
    print("=" * 84)
    print(f"DISAGREEMENT TALLY  ({args.contrast} vs {args.baseline})")
    print("=" * 84)
    print(tal.to_string(index=False))
    print("\n  FIX_CATCH  = M2 correctly caught hesitancy M1 missed")
    print("  BREAK_FP   = M2 wrongly fired where M1 correctly stayed silent")
    print("  FIX_REJECT = M2 correctly stayed silent where M1 over-fired")
    print("  BREAK_MISS = M2's facets were all too narrow, so it missed one M1 caught")
    md += ["## Disagreement tally", "", tal.to_markdown(index=False), ""]

    ex = pd.DataFrame(examples_all)
    if len(ex):
        sole = ex[ex["sole"]]
        att = (sole.groupby(["axis", "facet"])["sign"]
               .agg(fixes=lambda s: int((s > 0).sum()),
                    breaks=lambda s: int((s < 0).sum()))
               .reset_index())
        att["net"] = att["fixes"] - att["breaks"]
        att["hypothesis"] = att["facet"].map(
            lambda f: FL.get(f, {}).get("text", ""))
        att = att.sort_values("net", ascending=False)
        print("\n" + "=" * 84)
        print("PER-FACET ATTRIBUTION (only posts where that facet fired ALONE)")
        print("=" * 84)
        print(att[["axis", "facet", "fixes", "breaks", "net"]].to_string(index=False))
        earners = att[att["net"] > 0]["facet"].tolist()
        losers = att[att["net"] < 0]["facet"].tolist()
        print(f"\n  earn their place: {', '.join(earners) or 'none'}")
        print(f"  net harmful:      {', '.join(losers) or 'none'}")
        print("  Facets absent from this table never fired alone, so they never "
              "changed a decision on their own.")
        md += ["## Per-facet attribution",
               "",
               "Counts posts where the facet was the **only** condition that "
               "fired, so it alone flipped the decision.", "",
               att[["axis", "facet", "fixes", "breaks", "net",
                    "hypothesis"]].to_markdown(index=False), ""]

    # ------------------------------------------------ worked examples
    md += ["## Examples", ""]
    print("\n" + "=" * 84)
    print("EXAMPLES")
    print("=" * 84)
    for (axis, mode, model), g in df.groupby(["axis", "mode", "model"]):
        a = g[g["method"] == args.baseline].set_index("source_row")
        b = g[g["method"] == args.contrast].set_index("source_row")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        y, pa, pb = a["gold"].to_numpy(), a["pred"].to_numpy(), b["pred"].to_numpy()
        md += [f"### {axis} — {mode} / {model.split('/')[-1]}", ""]
        for bname, mask, blurb in (
            ("FIX_CATCH", (y == 1) & (pa == 0) & (pb == 1),
             "M2 correct, M1 missed it — what the extra detail bought"),
            ("BREAK_FP", (y == 0) & (pa == 0) & (pb == 1),
             "M2 wrong, M1 right — what the extra detail cost"),
            ("BREAK_MISS", (y == 1) & (pa == 1) & (pb == 0),
             "facets too narrow to match a post the vague prompt caught"),
        ):
            sel = b[mask].head(args.examples)
            if not len(sel):
                continue
            print(f"\n--- {axis} | {mode}/{model.split('/')[-1]}  {bname} ---")
            md += [f"**{bname}** — {blurb}", ""]
            for sr, r in sel.iterrows():
                fs = fired_set(r.get("fired", ""))
                why = "; ".join(
                    f"{f} ({FL.get(f, {}).get('name', '?')}): "
                    f"\"{FL.get(f, {}).get('text', '')}\"" for f in fs) or "(none)"
                print(f"  [row {sr}] gold={r['gold']}")
                print(f"    post : {clip(r.get('text', ''), 240)}")
                print(f"    fired: {why}")
                md += [f"- **row {sr}** (gold={r['gold']})",
                       f"  - post: {clip(r.get('text', ''), 400)}",
                       f"  - fired: {why}"]
            md += [""]

    out = args.out or os.path.join(args.rundir, "error_analysis.md")
    with open(out, "w") as f:
        f.write("\n".join(md))
    tal.to_csv(os.path.join(args.rundir, "disagreement_tally.csv"), index=False)
    if len(ex):
        att.to_csv(os.path.join(args.rundir, "facet_attribution.csv"),
                   index=False)
    print(f"\nwrote {out}")
    print(f"      {os.path.join(args.rundir, 'disagreement_tally.csv')}")
    if len(ex):
        print(f"      {os.path.join(args.rundir, 'facet_attribution.csv')}")


if __name__ == "__main__":
    main()
