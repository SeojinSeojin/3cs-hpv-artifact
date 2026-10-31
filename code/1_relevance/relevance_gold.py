#!/usr/bin/env python3
"""
relevance_gold.py - how the relevance gold set was built and corrected.

Criterion: relevant = about HPV in any way (infection, testing, warts,
cancer, or the vaccine).

  sample      initial draw: relevant from the 3Cs gold set, irrelevant from
              posts marked `i` with no 3Cs label, posts under --max-len chars
  apply       apply YOUR_LABEL from a filled review sheet (relevance_review.py)
              to a gold file; also rewrites a run's score files with the new
              labels, so nothing has to be re-scored
  candidates  draw extra posts for whichever class is short of --n
  finalize    add confirmed candidates, drop random extras of the other class,
              merge the candidates' scores into a new run directory

Released sequence (see data/labels/README.md):
  sample -> v1 ; review + apply -> v2 ; candidates/finalize -> v3 ;
  review + apply -> v4 ; candidates/finalize -> v5 (final, 100 / 100)
"""
import argparse
import glob
import os
import sys

import pandas as pd

POS = {"relevant", "r", "1", "yes", "y"}
NEG = {"irrelevant", "i", "0", "no", "n", "not relevant"}


def read_any(p):
    if p.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(p)
    for enc in ("utf-8", "utf-8-sig", "cp1252", "mac-roman", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            pass
    raise ValueError(p)


def load_sheet(args):
    x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
    x["entry_id"] = x["entry_id"].astype(str)
    x["body"] = x["body"].fillna("").astype(str)
    x = x[(x.body.str.strip() != "") & (x.body.str.len() < args.max_len)].drop_duplicates("entry_id")
    find = lambda k: next(c for c in x.columns if c.strip().lower().startswith(k))
    c_irr = find("irrelevant")
    c3 = [find("confidence"), find("complacency"), find("convenience")]
    blank = lambda s: s.isna() | s.astype(str).str.strip().isin(["", "nan"])
    is_i = x[c_irr].fillna("").astype(str).str.strip().str.lower().eq("i")
    no3 = pd.concat([blank(x[c]) for c in c3], axis=1).all(axis=1)
    g3 = set(read_any(args.gold3c).entry_id.astype(str))
    return x, is_i, no3, g3


def review_labels(path):
    rv = pd.read_excel(path, sheet_name="review")
    rv["entry_id"] = rv.entry_id.astype(str)
    col = next(c for c in rv.columns if c.startswith("YOUR_LABEL"))
    v = rv[col].fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(v) - POS - NEG - {"", "nan", "none"})
    if bad:
        sys.exit(f"unrecognised labels {bad}; use relevant / irrelevant")
    ok = v.isin(POS | NEG)
    return rv, dict(zip(rv.entry_id[ok], v[ok].isin(POS).astype(int)))


def relabel_run(rundir, newdir, labels, extra=None, keep=None):
    """Copy a run's score files with new labels; optionally add extra rows."""
    os.makedirs(newdir, exist_ok=True)
    for f in glob.glob(os.path.join(rundir, "gold*_*.csv")):
        name = os.path.basename(f)
        d = pd.read_csv(f)
        d["entry_id"] = d.entry_id.astype(str)
        if extra is not None:
            d = pd.concat([d, extra(name)], ignore_index=True)
        if keep is not None:
            key = ["entry_id"] + (["model", "prompt"] if "prompt" in d else [])
            d = d[d.entry_id.isin(keep)].drop_duplicates(key)
            miss = len(set(keep) - set(d.entry_id))
            if miss:
                print(f"  WARNING: {name} lacks {miss} of {len(keep)} gold posts")
        d["relevant"] = d.entry_id.map(labels).fillna(d.relevant).astype(int)
        d.to_csv(os.path.join(newdir, name), index=False)


def cmd_sample(args):
    x, is_i, no3, g3 = load_sheet(args)
    rel = x[x.entry_id.isin(g3) & ~is_i]
    irr = x[is_i & no3 & ~x.entry_id.isin(g3)]
    print(f"relevant pool {len(rel)}, irrelevant pool {len(irr)}")
    pick = lambda d: d.sample(n=min(args.n, len(d)), random_state=args.seed)
    g = pd.concat([pick(rel).assign(relevant=1), pick(irr).assign(relevant=0)]).sample(frac=1, random_state=args.seed)
    g[["entry_id", "body", "relevant", "subreddit", "Pandemic", "entry_type"]].to_csv(args.out, index=False)
    print(f"wrote {args.out}: {int(g.relevant.sum())} relevant, {int((1 - g.relevant).sum())} irrelevant")


def cmd_apply(args):
    _, fix = review_labels(args.review)
    g = read_any(args.gold)
    g["entry_id"] = g.entry_id.astype(str)
    old = g.relevant.copy()
    g["relevant"] = [fix.get(e, r) for e, r in zip(g.entry_id, g.relevant)]
    ch = g[g.relevant != old]
    g.to_csv(args.out, index=False)
    ch.assign(old=old[ch.index])[["entry_id", "old", "relevant", "body"]].to_csv(
        args.out.replace(".csv", "_changes.csv"), index=False, encoding="utf-8-sig")
    print(f"labels changed: {len(ch)}; now {int(g.relevant.sum())} relevant, {int((1 - g.relevant).sum())} irrelevant")
    if args.rundir:
        relabel_run(args.rundir, args.newdir, dict(zip(g.entry_id, g.relevant)))
        print(f"wrote {args.out} and {args.newdir}/ (same scores, new labels)")


def cmd_candidates(args):
    cur = read_any(args.gold)
    cur["entry_id"] = cur.entry_id.astype(str)
    n1, n0 = int(cur.relevant.sum()), int((1 - cur.relevant).sum())
    short = 1 if n1 < n0 else 0
    need = args.n - min(n1, n0)
    if need <= 0:
        sys.exit("already balanced")
    x, is_i, no3, g3 = load_sheet(args)
    pool = x[x.entry_id.isin(g3) & ~is_i] if short == 1 else x[is_i & no3 & ~x.entry_id.isin(g3)]
    pool = pool[~pool.entry_id.isin(set(cur.entry_id))]
    # random, not keyword-filtered: easy-only negatives would inflate precision
    cand = pool.sample(n=min(len(pool), max(args.min_cand, need * 3)), random_state=args.seed)
    out = cand[["entry_id", "body", "subreddit", "Pandemic", "entry_type"]].assign(relevant=short)
    out.to_csv(args.out, index=False)
    out[["entry_id", "subreddit", "body"]].assign(**{"YOUR_LABEL (relevant / irrelevant)": ""}).to_excel(
        args.out.replace(".csv", "_review.xlsx"), sheet_name="review", index=False)
    print(f"need {need} more {'relevant' if short else 'irrelevant'}; wrote {args.out} (score it with "
          f"run_relevance.py --gold) and {args.out.replace('.csv', '_review.xlsx')} (label it)")


def cmd_finalize(args):
    cur = read_any(args.gold)
    cur["entry_id"] = cur.entry_id.astype(str)
    cand = read_any(args.candidates)
    cand["entry_id"] = cand.entry_id.astype(str)
    _, lab = review_labels(args.candidates.replace(".csv", "_review.xlsx"))
    short = 1 if cur.relevant.sum() < (1 - cur.relevant).sum() else 0
    need = args.n - int((cur.relevant == short).sum())
    ok = [e for e in cand.entry_id if lab.get(e) == short][:need]
    if len(ok) < need:
        sys.exit(f"only {len(ok)} candidates confirmed, need {need}")
    new = cand[cand.entry_id.isin(ok)].assign(relevant=short)
    flipped = sum(1 for e in cand.entry_id if lab.get(e) == 1 - short)
    long_ = cur[cur.relevant != short]
    keep_long = long_.sample(n=args.n, random_state=args.seed) if len(long_) > args.n else long_
    g = pd.concat([cur[cur.relevant == short], new.reindex(columns=cur.columns), keep_long],
                  ignore_index=True).sample(frac=1, random_state=args.seed)
    g.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {int(g.relevant.sum())} relevant, {int((1 - g.relevant).sum())} irrelevant; "
          f"{flipped}/{len(lab)} labelled candidates belonged to the other class")
    labels = dict(zip(g.entry_id, g.relevant))

    def extra(name):
        if name == "gold_used.csv":
            return new.rename(columns={"body": "text"})[["entry_id", "relevant", "text"]]
        nf = os.path.join(args.cand_rundir, name)
        if not os.path.exists(nf):
            print(f"  WARNING: no candidate scores for {name}")
            return pd.DataFrame()
        n = pd.read_csv(nf)
        n["entry_id"] = n.entry_id.astype(str)
        return n[n.entry_id.isin(ok)]
    relabel_run(args.rundir, args.newdir, labels, extra=extra, keep=set(labels))
    print(f"wrote {args.newdir}/")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sheet", default="data/raw/hpv_all.xlsx")
    common.add_argument("--sheet-name", default="hpv_reddit_data_all")
    common.add_argument("--gold3c", default="data/labels/gold_merged.csv")
    common.add_argument("--max-len", type=int, default=1000)
    common.add_argument("--n", type=int, default=100)

    s = sub.add_parser("sample", parents=[common])
    s.add_argument("--seed", type=int, default=20261029)
    s.add_argument("--out", default="data/labels/relevance_gold_v1.csv")
    s = sub.add_parser("apply")
    s.add_argument("--review", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--rundir"); s.add_argument("--newdir")
    s = sub.add_parser("candidates", parents=[common])
    s.add_argument("--gold", required=True)
    s.add_argument("--seed", type=int, default=20261101)
    s.add_argument("--min-cand", type=int, default=6)
    s.add_argument("--out", default="results/balance_candidates.csv")
    s = sub.add_parser("finalize")
    s.add_argument("--gold", required=True)
    s.add_argument("--candidates", default="results/balance_candidates.csv")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=20261101)
    s.add_argument("--rundir", required=True, help="scores of the current gold")
    s.add_argument("--cand-rundir", required=True, help="scores of the candidates")
    s.add_argument("--newdir", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "apply": cmd_apply, "candidates": cmd_candidates,
     "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
