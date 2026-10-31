#!/usr/bin/env python3
"""
apply_corrections.py — turn an expert's free-text objections into an actual
corrected gold file, without editing anything by hand.

WHY A TOOL AND NOT A SPREADSHEET EDIT
-------------------------------------
The rationales say things like "this was mis-classified, it should be
complacency = +1". That is not machine-applicable: it names a new axis and a
new value in prose, and one objection can touch TWO axes (clear the wrong one,
set the right one). Editing gold_merged.csv by hand invites exactly the silent
misalignment that source_row already risks.

So corrections are made explicit first - one row per (source_row, axis, new
value) - then applied mechanically, to a NEW file, with a changelog.

STEP 1  extract the disputed rows into a correction sheet
    python apply_corrections.py --template exemplars.csv --out corrections.csv

STEP 2  fill `new_label` for each row: 1, -1, or NA
        1   = this axis shows hesitancy
        -1  = this axis does not
        NA  = this axis is not annotated for this post (blank it)
        leave blank to make no change to that axis

STEP 3  apply
    python apply_corrections.py gold_merged.csv corrections.csv \\
        --out gold_merged_v2.csv

The original is never modified. A changelog lists every cell that moved.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from hesitancy_prompts import CS
from run_hesitancy import HESITANCY_POLE
from csv_io import read_csv_any

COL_TEXT = "body_clean"
VALID = {"1", "-1", "NA"}


def make_template(exemplars, out):
    """Expand a filled exemplar sheet into one correction row per (post, axis).

    Three rows per post, not one: an objection often moves a post from one C
    to another, which is two edits (clear the wrong axis, set the right one).
    """
    d = read_csv_any(exemplars)
    if "label" in d.columns and "gold" not in d.columns:
        d = d.rename(columns={"label": "gold"})
    keep = ["axis", "source_row", "gold", "post_text"]
    keep = [c for c in keep if c in d.columns]
    t = d[keep].copy()
    if "rationale" in d.columns:
        t["expert_rationale"] = d["rationale"]
    # One row per axis per post: an objection often moves the label from one
    # axis to another, which is two edits, not one.
    rows = []
    for _, r in t.iterrows():
        for ax in CS:
            pole = HESITANCY_POLE[ax]
            rows.append({
                "source_row": r["source_row"],
                "axis": ax,
                "hesitant_is": f"{pole:+d}",
                "not_hesitant_is": f"{-pole:+d}",
                "current_label": (str(int(float(r["gold"])))
                                  if ax == r["axis"] and pd.notna(r.get("gold"))
                                  else ""),
                "new_label": "",
                "is_original_axis": "yes" if ax == r["axis"] else "",
                "post_text": str(r.get("post_text", ""))[:300],
                "expert_rationale": str(r.get("expert_rationale", ""))[:600],
            })
    out_df = pd.DataFrame(rows)
    # keep new_label textual so "NA" survives a spreadsheet round-trip
    out_df["new_label"] = out_df["new_label"].astype(str).replace("nan", "")
    out_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out}: {len(out_df)} rows "
          f"({out_df['source_row'].nunique()} posts x {len(CS)} axes)")
    print("""
Fill `new_label` per row. THREE distinct outcomes, not two:

  <hesitant_is>       this axis DOES show hesitancy
  <not_hesitant_is>   this axis is annotated and does NOT show hesitancy
                      -> stays in the dataset as a NEGATIVE example
  NA                  this axis is not applicable to this post at all
                      -> the post is DROPPED from this axis's dataset
  (blank)             no change

"Not hesitancy" is ambiguous in prose and the two readings are very
different. A post arguing HPV really does cause cancer is not out of scope
for complacency - it is the OPPOSITE of complacency, so it is a negative
example and belongs in the data. Coding it NA throws away signal you are
short of: convenience currently has only 17 negatives in total.

Reserve NA for posts the axis genuinely cannot speak to.

The polarity differs per axis, so the sheet spells it out per row in
`hesitant_is` / `not_hesitant_is`:""")
    for ax in CS:
        pole = HESITANCY_POLE[ax]
        print(f"  {ax:<12} {pole:+d} = hesitant    {-pole:+d} = not hesitant")
    print("\n`is_original_axis` marks the axis the post was labelled on; blank")
    print("rows on the other axes let an objection that moves a post to a")
    print("different C be recorded as two edits.")


def apply(gold_csv, corrections_csv, out_csv, force=False):
    """Write a corrected copy of the gold CSV plus a changelog.

    The original is never modified. Every correction is verified against the
    post text at that source_row before it is applied.
    """
    g = read_csv_any(gold_csv)
    # keep_default_na=False is essential: pandas parses the literal string
    # "NA" as a null value, which would turn a "clear this axis" instruction
    # into "no change" without a word of warning.
    c = read_csv_any(corrections_csv, dtype=str, keep_default_na=False)

    need = {"source_row", "axis", "new_label"}
    if not need <= set(c.columns):
        sys.exit(f"corrections file needs {need}, has {list(c.columns)}")

    c["new_label"] = c["new_label"].astype(str).str.strip()
    # a spreadsheet round-trip turns 1 into "1.0"
    c["new_label"] = c["new_label"].str.replace(r"^(-?\d+)\.0$", r"\1",
                                                regex=True)
    c = c[~c["new_label"].isin(["", "nan", "None"])]
    if not len(c):
        sys.exit("no rows with new_label filled in — nothing to apply")

    bad = c[~c["new_label"].str.upper().isin(VALID)]
    if len(bad):
        for _, r in bad.iterrows():
            print(f"  bad new_label {r['new_label']!r} at source_row "
                  f"{r['source_row']} / {r['axis']}")
        sys.exit(f"new_label must be one of {sorted(VALID)}")

    bad_ax = c[~c["axis"].isin(CS)]
    if len(bad_ax):
        sys.exit(f"unknown axis values: {sorted(set(bad_ax['axis']))}")

    # source_row is a POSITION in the gold CSV as loaded, assigned before any
    # filtering. Verify the post text still matches before touching anything.
    out = g.copy()
    changes, skipped = [], []
    for _, r in c.iterrows():
        i = int(r["source_row"])
        ax = r["axis"]
        if i < 0 or i >= len(out):
            skipped.append((i, ax, "source_row out of range"))
            continue
        if ax not in out.columns:
            skipped.append((i, ax, f"no column '{ax}' in gold"))
            continue
        expected = str(r.get("post_text", "") or "").strip()
        if expected and COL_TEXT in out.columns:
            actual = str(out.iloc[i][COL_TEXT])[:len(expected)].strip()
            if expected[:120] != actual[:120] and not force:
                skipped.append((i, ax, "post_text does not match this row — "
                                       "gold CSV changed? (--force to ignore)"))
                continue
        old = out.iloc[i][ax]
        new = np.nan if r["new_label"].upper() == "NA" else int(r["new_label"])
        old_s = "NA" if pd.isna(old) else str(int(float(old)))
        new_s = "NA" if pd.isna(new) else str(int(new))
        if old_s == new_s:
            continue
        out.iloc[i, out.columns.get_loc(ax)] = new
        meaning = ("hesitant" if new == HESITANCY_POLE[ax]
                   else "dropped" if pd.isna(new) else "not hesitant")
        changes.append(dict(source_row=i, axis=ax, old=old_s, new=new_s,
                            means=meaning,
                            post=str(out.iloc[i].get(COL_TEXT, ""))[:90]))

    if skipped:
        print(f"\n{len(skipped)} correction(s) SKIPPED:")
        for i, ax, why in skipped:
            print(f"  row {i} / {ax}: {why}")

    if not changes:
        print("\nno cells changed.")
        return

    out.to_csv(out_csv, index=False)
    log = pd.DataFrame(changes)
    log_path = os.path.splitext(out_csv)[0] + "_changelog.csv"
    log.to_csv(log_path, index=False)

    print(f"\n{len(changes)} cell(s) changed. wrote {out_csv}")
    print(f"                          and {log_path}\n")
    print(log[["source_row", "axis", "old", "new", "means"]]
          .to_string(index=False))
    n_drop = int((log["means"] == "dropped").sum())
    if n_drop:
        print(f"\n  {n_drop} cell(s) set to NA, which DROPS those posts from "
              f"that axis.\n  If any of them were merely 'not hesitant' "
              f"rather than out of scope,\n  code them "
              f"{{-pole}} instead — negative examples are scarce.")

    print("\nlabel counts before -> after:")
    for ax in CS:
        if ax not in g.columns:
            continue
        a = pd.to_numeric(g[ax], errors="coerce")
        b = pd.to_numeric(out[ax], errors="coerce")
        print(f"  {ax:<12} "
              f"+1: {int((a == 1).sum()):>4} -> {int((b == 1).sum()):<4}   "
              f"-1: {int((a == -1).sum()):>4} -> {int((b == -1).sum()):<4}   "
              f"NA: {int(a.isna().sum()):>4} -> {int(b.isna().sum()):<4}")
    print("\nThe original file was not modified. Re-run the experiment against")
    print(f"{out_csv}; every cached score stays valid because the cache keys")
    print("are per (model, condition, post text), not per label.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold_csv", nargs="?")
    ap.add_argument("corrections_csv", nargs="?")
    ap.add_argument("--out", default=None)
    ap.add_argument("--template", default=None,
                    help="build a correction sheet from a filled exemplars file")
    ap.add_argument("--force", action="store_true",
                    help="apply even if post_text does not match")
    args = ap.parse_args()

    if args.template:
        make_template(args.template, args.out or "corrections.csv")
        return
    if not (args.gold_csv and args.corrections_csv):
        ap.error("usage: apply_corrections.py gold.csv corrections.csv "
                 "--out gold_v2.csv   |   --template exemplars.csv")
    apply(args.gold_csv, args.corrections_csv,
          args.out or "gold_merged_v2.csv", args.force)


if __name__ == "__main__":
    main()
