#!/usr/bin/env python3
"""
relevance_review.py - one workbook of the posts the LLMs got wrong, for the
annotator to look at.

Collects every run directory given (e.g. with and without parent context) and
every prompt in them. A post is listed when, for at least one (run, prompt),
most models disagree with its current label at the 0.5 cut. Posts that are
wrong in more settings come first: those are the ones where the label, not the
model, is most worth a second look.

Sheet "review" is for the annotator: the post, the comment it replies to when
recorded, its current label, what most models said, and two empty columns to
fill. Model detail sits to the right. Sheet "summary" has counts.

USAGE
  python relevance_review.py --rundirs results/relevance_v3 results/relevance_v3_ctx
  python relevance_review.py --rundirs results/relevance_v3 --prompts R1_naive R4_3cs_scope
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundirs", nargs="+", required=True)
    ap.add_argument("--prompts", nargs="*", default=None)
    ap.add_argument("--sheet", default="hpv_all.xlsx")
    ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
    ap.add_argument("--out", default="relevance_review.xlsx")
    args = ap.parse_args()

    gold = pd.read_csv(os.path.join(args.rundirs[0], "gold_used.csv"))
    gold["entry_id"] = gold["entry_id"].astype(str)

    frames = []
    for rd in args.rundirs:
        run = os.path.basename(os.path.normpath(rd))
        for f in sorted(glob.glob(os.path.join(rd, "gold*_*.csv"))):
            if f.endswith("gold_used.csv"):
                continue
            d = pd.read_csv(f)
            d["run"] = run
            frames.append(d)
    if not frames:
        sys.exit("no score files found in " + ", ".join(args.rundirs))
    S = pd.concat(frames, ignore_index=True)
    S["entry_id"] = S["entry_id"].astype(str)
    if args.prompts:
        S = S[S["prompt"].isin(args.prompts)]
    S["setting"] = S["run"] + " / " + S["prompt"]
    S["wrong"] = ((S["p"] > 0.5).astype(int) != S["relevant"]).astype(int)

    # per post x setting: how many models wrong, mean P(relevant)
    g = (S.groupby(["entry_id", "setting"])
           .agg(n_wrong=("wrong", "sum"), n_models=("wrong", "size"), mean_p=("p", "mean"))
           .reset_index())
    g["majority_wrong"] = g["n_wrong"] > g["n_models"] / 2
    settings = sorted(g["setting"].unique())

    per = g.pivot(index="entry_id", columns="setting", values="majority_wrong").fillna(False)
    pp = g.pivot(index="entry_id", columns="setting", values="mean_p")
    nw = g.pivot(index="entry_id", columns="setting", values="n_wrong")
    nm = g.pivot(index="entry_id", columns="setting", values="n_models")

    rows = gold.set_index("entry_id").reindex(per.index)
    review = pd.DataFrame(index=per.index)
    review["settings_wrong"] = per.sum(axis=1).astype(int)
    review = review[review["settings_wrong"] > 0]

    # context from the sheet: subreddit, parent text
    sub, parent = {}, {}
    if os.path.exists(args.sheet):
        x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
        x["entry_id"] = x["entry_id"].astype(str)
        body = dict(zip(x["entry_id"], x["body"].fillna("").astype(str)))
        sub = dict(zip(x["entry_id"], x["subreddit"].astype(str)))
        pc = next((c for c in x.columns if c.strip().lower() == "parent_comment_id"), None)
        if pc:
            par = x[pc].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            for eid, p_ in zip(x["entry_id"], par):
                if p_ not in ("", "nan", "None"):
                    parent[eid] = body.get("t1_" + p_, "")

    idx = review.index
    lab = rows.loc[idx, "relevant"].astype(int)
    out = pd.DataFrame({
        "entry_id": idx,
        "subreddit": [sub.get(i, "") for i in idx],
        "current_label": np.where(lab == 1, "relevant", "irrelevant"),
        "models_say": np.where(lab == 1, "irrelevant", "relevant"),
        "error_type": np.where(lab == 1, "LLM missed a relevant post",
                               "LLM kept an irrelevant post"),
        "post": rows.loc[idx, "text"].astype(str).str.slice(0, 3000).values,
        "replies_to": [parent.get(i, "")[:1500] for i in idx],
        "YOUR_LABEL (relevant / irrelevant)": "",
        "NOTE": "",
        "settings_wrong": review["settings_wrong"].values,
        "settings_total": len(settings),
    })
    for s in settings:
        out[f"{s}: models wrong"] = [
            f"{int(nw.loc[i, s])}/{int(nm.loc[i, s])}" if pd.notna(nw.loc[i, s]) else ""
            for i in idx]
        out[f"{s}: mean P(relevant)"] = pp.loc[idx, s].round(2).values
    out = out.sort_values(["settings_wrong", "error_type"], ascending=[False, True])

    # summary
    summ = []
    for s in settings:
        q = g[g["setting"] == s]
        m = q.merge(gold[["entry_id", "relevant"]], on="entry_id")
        summ.append(dict(setting=s,
                         missed_relevant=int((m.majority_wrong & (m.relevant == 1)).sum()),
                         kept_irrelevant=int((m.majority_wrong & (m.relevant == 0)).sum()),
                         posts=len(m)))
    summ = pd.DataFrame(summ)
    summ.loc[len(summ)] = dict(setting="listed in review (wrong in >=1 setting)",
                               missed_relevant=int((out.current_label == "relevant").sum()),
                               kept_irrelevant=int((out.current_label == "irrelevant").sum()),
                               posts=len(gold))

    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="review", index=False)
        summ.to_excel(xw, sheet_name="summary", index=False)
        pd.DataFrame({"how to read": [
            "Each row is a post where most models disagreed with its current label.",
            "settings_wrong: in how many of the runs/prompts most models disagreed. Higher = more worth checking.",
            "replies_to: the comment this post replies to, when the data records one.",
            "Please fill YOUR_LABEL with relevant or irrelevant, and NOTE with anything that explains it.",
            "Relevant means: about HPV in any way (infection, testing, warts, cancer, or the HPV vaccine). Not relevant: no HPV at all, e.g. only COVID-19 or other vaccines.",
        ]}).to_excel(xw, sheet_name="guide", index=False)

        from openpyxl.styles import Alignment, Font, PatternFill
        ws = xw.sheets["review"]
        widths = {"A": 14, "B": 16, "C": 12, "D": 12, "E": 24, "F": 70, "G": 45, "H": 18, "I": 30}
        for col, wdt in widths.items():
            ws.column_dimensions[col].width = wdt
        fill = PatternFill("solid", fgColor="FFF2CC")
        for row in ws.iter_rows():
            for cell in row:
                cell.font = Font(name="Arial", size=10, bold=cell.row == 1)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if cell.column_letter in ("H", "I") and cell.row > 1:
                    cell.fill = fill
        ws.freeze_panes = "B2"
        for name in ("summary", "guide"):
            s2 = xw.sheets[name]
            for c in s2.columns:
                s2.column_dimensions[c[0].column_letter].width = 40 if name == "summary" else 110
            for row in s2.iter_rows():
                for cell in row:
                    cell.font = Font(name="Arial", size=10, bold=cell.row == 1)

    print(summ.to_string(index=False))
    print(f"\nwrote {args.out}: {len(out)} posts to review "
          f"({(out.current_label == 'relevant').sum()} labelled relevant, "
          f"{(out.current_label == 'irrelevant').sum()} labelled irrelevant)")


if __name__ == "__main__":
    main()
