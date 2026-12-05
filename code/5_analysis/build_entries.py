#!/usr/bin/env python3
"""
build_entries.py — one tidy entry-level table for every downstream analysis.

The corpus score files carry only item_id, period and the per-axis
predictions. Every analysis the advisor asked for needs more: subreddit (to
test whether the decline is a community-mix artifact), thread id (because
comments cluster within threads and cannot be treated as independent), and
date (for a monthly series instead of three blocks). All of that lives in
the source sheet, so it is joined on here once rather than in each script.

Output: entries.csv, one row per item per model, with
    item_id, model, period, date, month, subreddit, entry_type, thread_id,
    is_labelled, p_confidence, pred_confidence, p_complacency,
    pred_complacency, hesitant

`hesitant` is 1 when either axis fires. Convenience is excluded throughout:
with 17 minority-class items its estimates are not stable.

USAGE
    python build_entries.py --corpus-glob 'corpus_*.csv'
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

AXES = ["confidence", "complacency"]


def read_any(path, **kw):
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def col(df, *stems):
    for s in stems:
        for c in df.columns:
            if str(c).strip().lower().replace(" ", "") == s.replace(" ", ""):
                return c
    for s in stems:
        for c in df.columns:
            if str(c).strip().lower().startswith(s):
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="hpv_all.xlsx")
    ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
    ap.add_argument("--gold", default="gold_merged.csv")
    ap.add_argument("--corpus-glob", default="corpus_*.csv")
    ap.add_argument("--final", default=None,
                    help="hpv_all_final.csv: gold posts in it are added with their human labels")
    ap.add_argument("--out", default="entries.csv")
    args = ap.parse_args()

    x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
    c_id = col(x, "entry_id")
    meta = pd.DataFrame({
        "item_id": x[c_id].astype(str),
        "subreddit": x[col(x, "subreddit")].astype(str),
        "entry_type": x[col(x, "entry_type")].astype(str).str.lower()
        if col(x, "entry_type") else "item",
        "date": pd.to_datetime(x[col(x, "date_submitted", "date")],
                               errors="coerce", format="mixed", utc=True)
        if col(x, "date_submitted", "date") else pd.NaT,
    })
    c_par = col(x, "parent_comment_id")
    # parent_comment_id is stored without the type prefix ('er26kx1'), while
    # entry_id carries it ('t1_abc1234'), so a naive join matches nothing.
    # 54% of comments have no parent at all: those are top-level replies whose
    # submission is not recorded anywhere in the sheet, so their thread cannot
    # be recovered from this file. They keep their own id and stand alone.
    if c_par is not None:
        par = x[c_par].astype(str).str.strip()
        par = par.where(~par.isin(["nan", "", "None"]))
        meta["parent_id"] = np.where(par.notna(), "t1_" + par.fillna(""), None)
    else:
        meta["parent_id"] = None

    # Walk up to the thread root so that a chain of replies shares one id.
    parent_of = dict(zip(meta["item_id"], meta["parent_id"]))

    def root(i, _seen=None):
        seen = set()
        while True:
            p = parent_of.get(i)
            if p is None or p not in parent_of or p in seen:
                return i
            seen.add(i)
            i = p

    meta["thread_id"] = [root(i) for i in meta["item_id"]]
    meta["month"] = meta["date"].dt.to_period("M").astype(str)

    labelled = set()
    if os.path.exists(args.gold):
        g = read_any(args.gold)
        if "entry_id" in g.columns:
            labelled = set(g["entry_id"].astype(str))

    frames = []
    for f in sorted(glob.glob(args.corpus_glob)):
        base = os.path.basename(f)
        if base.startswith("corpus_scores"):
            continue
        d = read_any(f)
        if "item_id" not in d.columns or "period" not in d.columns:
            print(f"  skipped {base} (not a corpus score file)")
            continue
        model = re.sub(r"^corpus_|\.csv$", "", base)
        keep = ["item_id", "period"] + [c for a in AXES
                                        for c in (f"p_{a}", f"pred_{a}")
                                        if c in d.columns]
        d = d[keep].copy()
        d["item_id"] = d["item_id"].astype(str)
        d["model"] = model
        frames.append(d)

    if not frames:
        raise SystemExit(f"no corpus files matched {args.corpus_glob}")

    e = pd.concat(frames, ignore_index=True)
    e["label_source"] = "model"

    # Gold posts are not scored by the models (--exclude-gold); they enter
    # every analysis with their human labels instead. Hesitant pole:
    # confidence -1, complacency +1. An axis left blank by the annotator did
    # not speak to that axis and counts as not hesitant on it.
    if args.final and os.path.exists(args.gold):
        fin = read_any(args.final)
        fin["entry_id"] = fin["entry_id"].astype(str)
        per = fin.set_index("entry_id")["period"].astype(str).str.upper().str.replace("-", "_")
        g = read_any(args.gold)
        g["entry_id"] = g["entry_id"].astype(str)
        g = g[g.entry_id.isin(per.index)].drop_duplicates("entry_id")
        pole = {"confidence": -1, "complacency": 1}
        lab = pd.DataFrame({"item_id": g.entry_id, "period": g.entry_id.map(per)})
        for a in AXES:
            v = pd.to_numeric(g[a], errors="coerce") if a in g.columns else np.nan
            lab[f"pred_{a}"] = (v == pole[a]).astype(int).to_numpy()
            lab[f"p_{a}"] = np.nan
        # Some gold posts were scored anyway (run_full_corpus skips only those
        # with a confidence/complacency/convenience label it recognises). The
        # human label wins for every gold post, so drop their model rows.
        replaced = int(e.item_id.isin(set(lab.item_id)).sum() / max(e.model.nunique(), 1))
        e = e[~e.item_id.isin(set(lab.item_id))]
        if len(lab):
            e = pd.concat([e] + [lab.assign(model=m, label_source="human")
                                 for m in e.model.unique()], ignore_index=True)
        print(f"  {len(lab)} gold posts enter with human labels for each model "
              f"({replaced} of them had model scores, which were replaced)")
    e = e.merge(meta, on="item_id", how="left")
    e["is_labelled"] = e["item_id"].isin(labelled)
    pcols = [f"pred_{a}" for a in AXES if f"pred_{a}" in e.columns]
    e["hesitant"] = e[pcols].max(axis=1)

    e.to_csv(args.out, index=False, encoding="utf-8")
    print(f"wrote {args.out}: {len(e)} rows, {e.model.nunique()} models, "
          f"{e.item_id.nunique()} items")
    miss = e["subreddit"].isna().sum()
    if miss:
        print(f"  WARNING: {miss} rows have no subreddit (id mismatch)")
    print(f"  threads: {e.thread_id.nunique()}; "
          f"items per thread median "
          f"{e.drop_duplicates('item_id').groupby('thread_id').size().median():.0f}")
    print(f"  months: {e.month.nunique()} "
          f"({e.month.min()} to {e.month.max()})")


if __name__ == "__main__":
    main()