#!/usr/bin/env python3
"""Draw the next labelling batch for the 3Cs HPV project.

Only unlabelled items are drawn (gold entry_ids are always excluded).
  top-up : subreddits with corpus share >= --floor get filled to
              --min-per-sub labels. Smaller subreddits are pooled as "_other"
              and not topped up. Sampling inside each stratum is uniform
              random (never by model score or disagreement).

Outputs (in --out-dir):
  label_batch.xlsx      what the annotator sees
  label_manifest.csv    entry_id, stratum, subreddit, period
  draw_summary.csv      per-stratum corpus share, gold count, drawn

Usage:
  python draw_balanced.py --corpus hpv_all.xlsx --gold gold_merged.csv
  python draw_balanced.py ... --floor 0.02 --min-per-sub 15 --seed 20261026
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

SHEET = "hpv_reddit_data_all"
ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "mac_roman")
OTHER = "_other"


def read_table(path, sheet=None):
    if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(path, sheet_name=sheet or 0)
    last = None
    for enc in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise last


def find_col(df, *names):
    low = {c.strip().lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    for c in df.columns:  # loose match, e.g. "irrelevant topic(i)"
        if any(n.lower() in c.lower() for n in names):
            return c
    return None


def load_corpus(path):
    df = read_table(path, SHEET)
    id_c = find_col(df, "entry_id")
    body_c = find_col(df, "body")
    sub_c = find_col(df, "subreddit")
    irr_c = find_col(df, "irrelevant topic(i)", "irrelevant")
    per_c = find_col(df, "Pandemic")
    for name, c in [("entry_id", id_c), ("body", body_c), ("subreddit", sub_c)]:
        if c is None:
            sys.exit(f"corpus: column '{name}' not found. Columns: {list(df.columns)}")

    n0 = len(df)
    df = df.rename(columns={id_c: "entry_id", body_c: "body", sub_c: "subreddit"})
    if per_c:
        df = df.rename(columns={per_c: "period"})
    df["entry_id"] = df["entry_id"].astype(str).str.strip()
    df["body"] = df["body"].fillna("").astype(str)

    if irr_c:
        df = df[~df[irr_c].astype(str).str.strip().str.lower().eq("i")]
    df = df[df["body"].str.strip().ne("")]
    df = df[~df["body"].str.strip().str.lower().isin(["[deleted]", "[removed]"])]
    df = df.drop_duplicates("entry_id")
    key = df["body"].str.strip().str.lower()
    df = df[~key.duplicated()]
    print(f"corpus: {n0} rows -> {len(df)} after filtering (expected ~9,923)")
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="hpv_all.xlsx")
    ap.add_argument("--gold", default="gold_merged.csv")
    ap.add_argument("--floor", type=float, default=0.02,
                    help="min corpus share for a subreddit to get its own stratum")
    ap.add_argument("--min-per-sub", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--out-dir", default="label_batch")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    corpus = load_corpus(args.corpus)
    gold = read_table(args.gold)
    gid_c = find_col(gold, "entry_id")
    if gid_c is None:
        sys.exit("gold: entry_id column not found")
    gold_ids = set(gold[gid_c].astype(str).str.strip())

    # strata from corpus share
    share = corpus["subreddit"].value_counts(normalize=True)
    big = set(share[share >= args.floor].index)
    corpus["stratum"] = np.where(corpus["subreddit"].isin(big), corpus["subreddit"], OTHER)
    corpus["is_gold"] = corpus["entry_id"].isin(gold_ids)

    missing = len(gold_ids - set(corpus["entry_id"]))
    if missing:
        print(f"warning: {missing} gold ids not in filtered corpus (not counted)")

    # 1. top-up
    rows, summary = [], []
    stratum_share = corpus["stratum"].value_counts(normalize=True)
    for st, grp in corpus.groupby("stratum"):
        n_gold = int(grp["is_gold"].sum())
        need = 0 if st == OTHER else max(0, args.min_per_sub - n_gold)
        pool = grp[~grp["is_gold"]]
        if need > len(pool):
            print(f"warning: {st} needs {need}, only {len(pool)} unlabelled")
            need = len(pool)
        if need:
            pick = pool.sample(n=need, random_state=rng.integers(1 << 31))
            rows.append(pick)
        summary.append({"stratum": st, "corpus_share": round(stratum_share[st], 4),
                        "corpus_n": len(grp), "gold_n": n_gold, "topup_drawn": need})

    if not rows:
        sys.exit("nothing to draw: every stratum already has enough labels")
    batch = pd.concat(rows, ignore_index=True)
    assert not batch["entry_id"].isin(gold_ids).any(), "gold item leaked into batch"
    batch = batch.sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)

    os.makedirs(args.out_dir, exist_ok=True)

    # manifest (keep private, do not send)
    man_cols = ["entry_id", "stratum", "subreddit"]
    if "period" in batch:
        man_cols.append("period")
    man = batch[man_cols].copy()
    man["seed"] = args.seed
    man.to_csv(os.path.join(args.out_dir, "label_manifest.csv"), index=False, encoding="utf-8")

    summ = pd.DataFrame(summary).sort_values("corpus_share", ascending=False)
    summ.to_csv(os.path.join(args.out_dir, "draw_summary.csv"), index=False, encoding="utf-8")

    # annotator sheet
    sheet = batch[["entry_id", "subreddit", "body"]].copy()
    for c in ["confidence", "complacency", "convenience", "notes"]:
        sheet[c] = ""
    out = os.path.join(args.out_dir, "label_batch.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        sheet.to_excel(xw, sheet_name="label", index=False)
        pd.DataFrame({"note": [
            "Same coding as the previous round.",
            "Hesitant pole: confidence -1, complacency +1, convenience -1.",
            "Leave a cell empty if that axis does not apply to the post.",
        ]}).to_excel(xw, sheet_name="guide", index=False)
        ws = xw.sheets["label"]
        ws.column_dimensions["C"].width = 90
        from openpyxl.styles import Alignment, Font
        for row in ws.iter_rows():
            for cell in row:
                cell.font = Font(name="Arial", bold=cell.row == 1)
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    print(summ.to_string(index=False))
    print(f"\ndrawn {len(batch)} unlabelled items")
    if "period" in batch:
        print("period mix:", batch["period"].value_counts().to_dict())
    print(f"wrote {args.out_dir}/label_batch.xlsx, label_manifest.csv, draw_summary.csv")


if __name__ == "__main__":
    main()
