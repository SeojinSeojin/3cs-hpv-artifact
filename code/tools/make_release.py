#!/usr/bin/env python3
"""
make_release.py - write the public, de-identified data release to data/release/.

Following the IRB protocol (IDs removed or hashed, no identifying information):
  - Reddit entry IDs are replaced by pseudonymous IDs (E00001, ...). The same
    entry has the same pseudonym in every file, and reply and thread links are
    kept, but the pseudonyms cannot be mapped back to Reddit. The key is not
    written anywhere.
  - Posting time is reduced to the month.
  - No post or comment text, flair, score or author hash is written.

Run after the full pipeline (./run_all.sh), from the artifact root:

  python code/tools/make_release.py

Files (columns in data/release/README.md):
  entries.csv               all collected entries: subreddit, month, period, relevance, final corpus
  labels_relevance.csv      relevance validation set (200)
  labels_labelled_set.csv   3Cs labelled set (542), first author
  labels_test_set.csv       held-out test set (100), coder 1 and coder 2
  model_scores.csv          each model's scores and labels for the final corpus (+ ENSEMBLE)
  model_scores_ensemble.csv ENSEMBLE only (input of the ensemble analyses)
  thresholds.csv            matched threshold per model and dimension
"""
import argparse
import os
import re
import secrets

import numpy as np
import openpyxl
import pandas as pd

FORBIDDEN_COLUMNS = {"body", "body_clean", "text", "title", "flair", "author_id", "upvotes",
                     "date", "date_utc", "date_submitted"}
REDDIT_ID = re.compile(r"^t[1-6]_[0-9a-z]+$")


def read_xlsx(path, sheet=None):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def col(d, prefix):
    return next(c for c in d.columns if c and str(c).strip().lower().startswith(prefix))


def code(s):
    """Human code as an integer (-1, 0, 1) or blank."""
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def fullname(x):
    """Reddit ID with its type prefix; parent comment IDs are stored without 't1_'."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    x = str(x).strip()
    if x in ("", "None", "nan"):
        return None
    return x if REDDIT_ID.match(x) else "t1_" + x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/hpv_all.xlsx")
    ap.add_argument("--final", default="data/derived/hpv_all_final.csv")
    ap.add_argument("--excluded", default="data/derived/hpv_all_excluded.csv")
    ap.add_argument("--relevance", default="data/labels/relevance_gold_v5.csv")
    ap.add_argument("--gold", default="data/labels/gold_merged.csv")
    ap.add_argument("--coders", nargs=2, default=["data/labels/coder1.xlsx", "data/labels/coder2.xlsx"])
    ap.add_argument("--entries", default="results/entries_matched.csv")
    ap.add_argument("--outdir", default="data/release")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    raw = read_xlsx(args.raw, "hpv_reddit_data_all")
    raw["entry_id"] = raw.entry_id.astype(str)
    fin = pd.read_csv(args.final, low_memory=False, dtype={"entry_id": str})
    exc = pd.read_csv(args.excluded, low_memory=False, dtype={"entry_id": str})
    scored = pd.read_csv(args.entries, low_memory=False, dtype={"item_id": str, "parent_id": str, "thread_id": str})
    ens = pd.read_csv(args.entries.replace(".csv", "_ensemble.csv"), low_memory=False,
                      dtype={"item_id": str, "parent_id": str, "thread_id": str})
    rel = pd.read_csv(args.relevance, dtype={"entry_id": str})
    gold = pd.read_csv(args.gold, dtype={"entry_id": str})
    coders = {}
    for name, path in zip(["coder1", "coder2"], args.coders):
        d = read_xlsx(path)
        coders[name] = pd.DataFrame({"entry_id": d[col(d, "entry_id")].astype(str).str.strip(),
                                     f"{name}_confidence": code(d[col(d, "confidence")]),
                                     f"{name}_complacency": code(d[col(d, "complacency")])})

    # ---- pseudonyms: collected entries first (E), then parents outside the collection (P),
    # each in a random order drawn from the OS so the key cannot be rebuilt
    entry_ids = list(raw.entry_id)
    others = set()
    for s in [raw.parent_comment_id.map(fullname), scored.parent_id.map(fullname), ens.parent_id.map(fullname),
              scored.thread_id, ens.thread_id]:
        others |= {x for x in s.dropna() if x not in set(entry_ids)}
    rng = np.random.default_rng(secrets.randbits(128))
    key = {}
    for prefix, ids in [("E", sorted(set(entry_ids))), ("P", sorted(others))]:
        width = max(5, len(str(len(ids))))
        for n, i in enumerate(rng.permutation(len(ids)), start=1):
            key[ids[i]] = f"{prefix}{n:0{width}d}"
    for name, ids in [("labelled set", gold.entry_id), ("relevance set", rel.entry_id),
                      ("final corpus", scored.item_id)] + [(n, d.entry_id) for n, d in coders.items()]:
        missing = set(ids) - set(key)
        if missing:
            raise SystemExit(f"{name}: {len(missing)} IDs are not in {args.raw}")
    pseudo = lambda s: s.map(lambda x: key.get(fullname(x)) if fullname(x) else None)

    out = {}

    # ---- all collected entries
    in_final = set(scored.item_id)
    decided = pd.concat([fin.assign(relevant=True, excluded_reason=""),
                         exc[["entry_id", "period", "relevance_source", "relevance_p", "relevant", "excluded_reason"]]])
    decided = decided.drop_duplicates("entry_id").set_index("entry_id")
    e = pd.DataFrame({"entry_id": raw.entry_id, "entry_type": raw.entry_type, "subreddit": raw.subreddit,
                      "month": pd.to_datetime(raw.date_submitted, utc=True, format="mixed").dt.strftime("%Y-%m"),
                      "parent_comment_id": raw.parent_comment_id})
    for c in ["period", "relevance_source", "relevance_p", "relevant", "excluded_reason"]:
        e[c] = e.entry_id.map(decided[c])
    e["relevance_p"] = e.relevance_p.round(4)
    e["relevant"] = e.relevant.astype(float).eq(1)
    e["in_final_corpus"] = e.entry_id.isin(in_final)
    e["duplicate_text_removed"] = e.relevant & ~e.in_final_corpus
    e["parent_comment_id"] = pseudo(e.parent_comment_id)
    e["entry_id"] = pseudo(e.entry_id)
    out["entries.csv"] = e.sort_values("entry_id")

    # ---- human labels
    out["labels_relevance.csv"] = pd.DataFrame({"entry_id": pseudo(rel.entry_id), "relevant": rel.relevant})
    out["labels_labelled_set.csv"] = pd.DataFrame({
        "entry_id": pseudo(gold.entry_id), "period": gold.period,
        "confidence": code(gold.confidence), "complacency": code(gold.complacency),
        "convenience": code(gold.convenience)})
    t = coders["coder1"].merge(coders["coder2"], on="entry_id", how="outer")
    t["entry_id"] = pseudo(t.entry_id)
    out["labels_test_set.csv"] = t

    # ---- model output (month kept, exact time dropped)
    for name, d in [("model_scores.csv", scored), ("model_scores_ensemble.csv", ens)]:
        d = d.drop(columns=["date"]).copy()
        for c in ["item_id", "parent_id", "thread_id"]:
            d[c] = pseudo(d[c])
        out[name] = d
    out["thresholds.csv"] = pd.read_csv(args.entries.replace(".csv", "_thresholds.csv"))

    for name, d in out.items():
        bad = FORBIDDEN_COLUMNS & {str(c).lower() for c in d.columns}
        if bad:
            raise SystemExit(f"{name}: refusing to write identifying columns {sorted(bad)}")
        leaked = d.astype(str).apply(lambda s: s.str.match(REDDIT_ID.pattern)).to_numpy().any()
        if leaked:
            raise SystemExit(f"{name}: a Reddit ID is still present; refusing to write")
    for name, d in out.items():
        d.to_csv(os.path.join(args.outdir, name), index=False)
        print(f"  {name:28} {len(d):6} rows  {list(d.columns)}")
    print(f"wrote {args.outdir}/ (pseudonymous IDs; the key is not saved)")


if __name__ == "__main__":
    main()
