#!/usr/bin/env python3
"""
build_final.py - make hpv_all_final.csv: in-period, HPV-relevant posts only.

Rules
  1. Period by date_submitted (inclusive):
       Pre_Covid   2018-01-01 .. 2020-01-31
       Covid       2020-02-01 .. 2023-05-05
       Post_Covid  2023-05-06 .. 2024-12-31
     Anything outside, or with no readable date, is dropped.
  2. Relevance (criterion: about HPV in any way)
       in gold_merged.csv (3Cs labelled)      -> relevant, not re-judged
       in a human relevance file (--labels)   -> that label
       everything else                        -> model decides
       in a --keep-subs subreddit                -> relevant (HPV-dedicated community)
     Old `i` marks are NOT trusted: under the agreed criterion a sizeable
     share of them turned out to be about HPV, so those rows go to the model
     too. Pass --trust-i to keep the old behaviour.
  Also dropped first, as in every earlier run: empty bodies, duplicate ids.

Two stages, because the model needs to score the posts in between:

  python build_final.py list
      -> to_judge.csv (only the posts the model has to decide)
  python run_relevance.py --corpus to_judge.csv --outdir results/rel_corpus
  python build_final.py build
      -> hpv_all_final.csv, hpv_all_excluded.csv, build_final_summary.txt

The model decision is the mean P(relevant) over the models found in
results/rel_corpus, cut at the threshold that keeps >= 95% of relevant posts
on the labelled relevance set (results/rel_v5), computed here so the two
always match.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

PERIODS = [("Pre_Covid", "2018-01-01", "2020-01-31"),
           ("Covid", "2020-02-01", "2023-05-05"),
           ("Post_Covid", "2023-05-06", "2024-12-31")]
POS = {"1", "1.0", "relevant", "r", "yes", "y", "true"}
NEG = {"0", "0.0", "irrelevant", "i", "no", "n", "false", "not relevant"}


def read_any(p):
    if p.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(p)
    for enc in ("utf-8", "utf-8-sig", "cp1252", "mac-roman", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            pass
    raise ValueError(p)


def load(args):
    x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
    x["entry_id"] = x["entry_id"].astype(str)
    log = []

    def drop(mask, reason):
        nonlocal x
        log.append(x[mask].assign(excluded_reason=reason))
        x = x[~mask]

    body = x["body"].fillna("").astype(str)
    drop(body.str.strip() == "", "empty body")
    drop(x.duplicated("entry_id"), "duplicate entry_id")

    # 1. period from the date, not from the Pandemic column
    dc = next(c for c in x.columns if c.strip().lower() in ("date_submitted", "date"))
    dt = pd.to_datetime(x[dc], errors="coerce", format="mixed", utc=True).dt.tz_localize(None).dt.normalize()
    x["period"] = None
    for name, a, b in PERIODS:
        x.loc[(dt >= a) & (dt <= b), "period"] = name
    drop(dt.isna(), "no readable date")
    drop(x["period"].isna(), "outside study period")
    pc = next((c for c in x.columns if c.strip().lower() == "pandemic"), None)
    if pc:
        mism = (x[pc].astype(str).str.replace("-", "_").str.lower()
                != x["period"].str.lower())
        if mism.any():
            print(f"  NOTE: {int(mism.sum())} rows: Pandemic column disagrees with the date; "
                  f"'period' (from the date) is used")
    return x, log


def human_labels(args, x):
    g3 = set(read_any(args.gold3c)["entry_id"].astype(str))
    lab = {}
    for f in args.labels:
        d = read_any(f)
        col = next(c for c in d.columns if c.strip().lower() in ("relevant", "relevance", "label")
                   or c.startswith("YOUR_LABEL"))
        v = d[col].fillna("").astype(str).str.strip().str.lower()
        for e, s in zip(d["entry_id"].astype(str), v):
            if s in POS: lab[e] = 1
            elif s in NEG: lab[e] = 0
    clash = [e for e in x.entry_id if e in g3 and lab.get(e) == 0]
    if clash:
        print(f"  NOTE: {len(clash)} posts are in {args.gold3c} but you relabelled them irrelevant; "
              f"kept as relevant (gold rule). ids: {', '.join(clash[:10])}")
    src = np.where(x.entry_id.isin(g3), "gold_3cs",
                   np.where(x.entry_id.isin(lab), "human_label", "model"))
    if args.keep_subs:
        src = np.where((src == "model") & x.subreddit.astype(str).isin(args.keep_subs).to_numpy(),
                       "hpv_subreddit", src)
    if args.trust_i:
        irr = next(c for c in x.columns if c.strip().lower().startswith("irrelevant"))
        is_i = x[irr].fillna("").astype(str).str.strip().str.lower().eq("i")
        src = np.where((src == "model") & is_i, "old_i_mark", src)
    return pd.Series(src, index=x.index), lab


def recall_threshold(y, s, target):
    pos = np.sort(s[y == 1])
    return float(pos[int(np.floor((1 - target) * len(pos)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "build"])
    ap.add_argument("--sheet", default="hpv_all.xlsx")
    ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
    ap.add_argument("--gold3c", default="gold_merged.csv")
    ap.add_argument("--labels", nargs="*", default=["relevance_gold_v5.csv"],
                    help="human relevance labels; later files win on conflicts")
    ap.add_argument("--trust-i", action="store_true")
    ap.add_argument("--keep-subs", nargs="*", default=[],
                    help="HPV-dedicated subreddits: every post there counts as relevant "
                         "(comments there are about HPV even without the word)")
    ap.add_argument("--labelled-run", default="results/rel_v5")
    ap.add_argument("--corpus-run", default="results/rel_corpus")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--out", default="hpv_all_final.csv")
    args = ap.parse_args()

    od = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(od, exist_ok=True)
    judge = os.path.join(od, "to_judge.csv")
    x, log = load(args)
    src, lab = human_labels(args, x)
    x["relevance_source"] = src
    print(f"in period: {len(x)} posts  |  " + ", ".join(
        f"{k} {v}" for k, v in x.relevance_source.value_counts().items()))

    if args.stage == "list":
        j = x[x.relevance_source == "model"][["entry_id", "body"]]
        j.to_csv(judge, index=False, encoding="utf-8")
        print(f"wrote {judge}: {len(j)} posts for the model\n"
              f"next: python run_relevance.py --corpus {judge} --outdir {args.corpus_run}")
        return

    # threshold from the labelled set, same models as the corpus run
    cfiles = sorted(glob.glob(os.path.join(args.corpus_run, "corpus_*.csv")))
    if not cfiles:
        sys.exit(f"no corpus_*.csv in {args.corpus_run}; run stage 'list' and run_relevance first")
    C = pd.concat([pd.read_csv(f) for f in cfiles]); C["entry_id"] = C.entry_id.astype(str)
    models = sorted(C.model.unique())
    L = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(args.labelled_run, "gold*_*.csv"))
                   if not f.endswith("gold_used.csv")])
    L = L[L.model.isin(models) & L.prompt.isin(C.prompt.unique())]
    le = L.groupby("entry_id").agg(p=("p", "mean"), y=("relevant", "first"))
    thr = recall_threshold(le.y.to_numpy().astype(int), le.p.to_numpy(float), args.target)
    print(f"model decision: mean of {models}, threshold {thr:.3f} "
          f"(keeps {args.target:.0%} of relevant posts on {args.labelled_run})")

    cp = C.groupby("entry_id").p.mean()
    x["relevance_p"] = x.entry_id.map(cp)
    need = x.relevance_source == "model"
    if x.loc[need, "relevance_p"].isna().any():
        sys.exit(f"{int(x.loc[need, 'relevance_p'].isna().sum())} posts have no model score; "
                 f"rerun stage 'list' and score to_judge.csv")
    x["relevant"] = np.select(
        [x.relevance_source == "gold_3cs", x.relevance_source == "human_label",
         x.relevance_source == "old_i_mark", x.relevance_source == "hpv_subreddit"],
        [1, x.entry_id.map(lab).fillna(0), 0, 1],
        default=(x.relevance_p >= thr).astype(int)).astype(int)

    log.append(x[x.relevant == 0].assign(excluded_reason="not relevant (" + x.relevance_source + ")"))
    final = x[x.relevant == 1].drop(columns=["relevant"])
    final.to_csv(args.out, index=False, encoding="utf-8")
    ex = pd.concat(log, ignore_index=True)
    ex.to_csv(os.path.join(od, "hpv_all_excluded.csv"), index=False, encoding="utf-8")

    lines = [f"final: {len(final)} posts -> {args.out}",
             f"excluded: {len(ex)} -> hpv_all_excluded.csv",
             "", "excluded by reason:", ex.excluded_reason.value_counts().to_string(),
             "", "final by period:", final.period.value_counts().reindex([p[0] for p in PERIODS]).to_string(),
             "", "final by relevance source:", final.relevance_source.value_counts().to_string(),
             "", "kept share by period (in-period posts):",
             x.groupby("period").relevant.mean().reindex([p[0] for p in PERIODS]).round(3).to_string(),
             "", "kept share by subreddit (top 12):",
             x.groupby("subreddit").relevant.agg(["size", "mean"]).sort_values("size", ascending=False)
              .head(12).round(3).to_string()]
    with open(os.path.join(od, "build_final_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
