#!/usr/bin/env python3
"""
review_errors.py — posts every model got wrong, packaged for the annotator.

error_analysis.py groups by (axis, mode, model), so it answers "where does
THIS model fail". This answers a different question: where do ALL the models
fail together? Four backbones from four labs agreeing on the opposite of the
gold label is not four independent mistakes. It usually means one of:

  - the post has no textual basis for the label (title-only submissions, a
    one-line headline where the annotator saw the linked article)
  - the prompt asks a narrower question than the annotation construct
  - the label is debatable

None of those is fixed by a better model, and all of them need the person who
wrote the codebook. So this writes a worksheet for them, not a report for us.

It also pulls a control sample the models all got RIGHT. A review packet with
only failures invites the reading that the classifier does not work; the
control shows what it does when the construct and the text line up.

USAGE
    python review_errors.py results/llm
    python review_errors.py results/cot --method M3_rubric
    python review_errors.py results/llm --axis convenience --top 40
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

SHORT_CHARS = 100          # below this, suspect the post text is truncated


def load(rundir):
    p = os.path.join(rundir, "predictions.csv")
    if not os.path.exists(p):
        sys.exit(f"missing {p} — run the experiment first")
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    sys.exit(f"could not decode {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--method", default="M1_definition",
                    help="which prompting method to judge on (default "
                         "M1_definition; use M3_rubric for a CoT run)")
    ap.add_argument("--axis", default=None, help="restrict to one axis")
    ap.add_argument("--top", type=int, default=30,
                    help="max unanimous errors per axis, most confident first")
    ap.add_argument("--control", type=int, default=5,
                    help="unanimous CORRECT posts per axis, as a control")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    df = load(args.rundir)
    need = {"source_row", "axis", "method", "model", "gold", "pred",
            "score", "text"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"predictions.csv lacks columns: {sorted(missing)}")

    df = df[df["method"] == args.method]
    if not len(df):
        sys.exit(f"no rows for method={args.method}. available: "
                 f"{sorted(load(args.rundir)['method'].unique())}")
    if args.axis:
        df = df[df["axis"] == args.axis]

    outdir = args.outdir or os.path.join(args.rundir, "review")
    os.makedirs(outdir, exist_ok=True)

    models = sorted(df["model"].unique())
    short = lambda m: m.split("/")[-1]
    print(f"  method={args.method}  models={len(models)}: "
          f"{', '.join(short(m) for m in models)}")
    if len(models) < 2:
        print("  WARNING: cross-model agreement needs >=2 models; "
              "with one model this is just its error list")

    md = [f"# Posts every model labelled differently from the gold label",
          "",
          f"Method: `{args.method}`.  Models: "
          + ", ".join(f"`{short(m)}`" for m in models) + ".",
          "",
          "Each model below is a separate system from a different lab. Where "
          "they all disagree with the gold label in the same direction, the "
          "disagreement is more likely to be about the post or the label "
          "definition than about any one model.",
          "",
          "`P` is each model's probability that the axis is present, so 0.99 "
          "means the model was confident, not that it was right. Rows are "
          "ordered by how confident the models were while disagreeing.",
          ""]

    summary = []
    for axis, g in df.groupby("axis"):
        wide = g.pivot_table(index="source_row", columns="model",
                             values=["pred", "score"], aggfunc="first")
        gold = g.drop_duplicates("source_row").set_index("source_row")["gold"]
        text = g.drop_duplicates("source_row").set_index("source_row")["text"]
        rat = None
        if "rationale" in g.columns and g["rationale"].notna().any():
            rat = (g[g["rationale"].notna()]
                   .drop_duplicates(["source_row", "model"])
                   .set_index(["source_row", "model"])["rationale"])

        have = [m for m in models if ("pred", m) in wide.columns]
        preds = wide["pred"][have]
        scores = wide["score"][have]
        covered = preds.notna().all(axis=1)
        preds, scores = preds[covered], scores[covered]
        gold_a = gold.reindex(preds.index)

        wrong_all = (preds.ne(gold_a, axis=0)).all(axis=1)
        right_all = (preds.eq(gold_a, axis=0)).all(axis=1)

        # confidence in the WRONG direction: distance from the gold label
        conf = (scores.sub(gold_a, axis=0)).abs().mean(axis=1)

        err = pd.DataFrame({
            "source_row": preds.index,
            "axis": axis,
            "gold_label": gold_a.values,
            "n_models": len(have),
            "mean_confidence_against_gold": conf.reindex(preds.index).values,
            "text_chars": text.reindex(preds.index).astype(str).str.len().values,
            "text": text.reindex(preds.index).values,
        }).set_index("source_row")
        for m in have:
            err[f"P_{short(m)}"] = scores[m]
        err["likely_truncated"] = err["text_chars"] < SHORT_CHARS
        err["REVIEW"] = ""      # keep / change / text insufficient
        err["ANNOTATOR_NOTE"] = ""

        e = err[wrong_all.reindex(err.index, fill_value=False)]
        e = e.sort_values("mean_confidence_against_gold", ascending=False)
        e = e.head(args.top)
        c = err[right_all.reindex(err.index, fill_value=False)].head(args.control)

        n_scored = int(covered.sum())
        n_wrong = int(wrong_all.sum())
        summary.append((axis, n_scored, n_wrong,
                        int(err.loc[wrong_all.reindex(err.index,
                            fill_value=False), "likely_truncated"].sum())))

        path = os.path.join(outdir, f"{axis}_review.csv")
        pd.concat([e.assign(bucket="all_models_disagree"),
                   c.assign(bucket="control_all_correct")]
                  ).to_csv(path, encoding="utf-8-sig")
        print(f"  {axis:<12} scored={n_scored:<4} all-models-wrong={n_wrong:<4}"
              f" -> {path}")

        md += [f"## {axis}", "",
               f"{n_wrong} of {n_scored} labelled posts "
               f"({n_wrong / max(n_scored, 1):.0%}) were labelled the opposite "
               f"way by every model. The {len(e)} where the models were most "
               f"confident are below.", ""]
        for sr, r in e.iterrows():
            md += [f"### row {sr} — gold = "
                   f"{'HESITANT' if r['gold_label'] == 1 else 'not hesitant'}"
                   + ("  **(post is only "
                      f"{int(r['text_chars'])} characters — the model may not "
                      "have had the text you labelled from)**"
                      if r["likely_truncated"] else ""), "",
                   "> " + str(r["text"])[:1200].replace("\n", "\n> "), "",
                   "| model | P(axis present) |", "|---|---|"]
            for m in have:
                md += [f"| {short(m)} | {r[f'P_{short(m)}']:.3f} |"]
            md += [""]
            if rat is not None:
                for m in have:
                    if (sr, m) in rat.index:
                        md += [f"*{short(m)} reasoning:* "
                               + str(rat.loc[(sr, m)])[:600], ""]

    md_path = os.path.join(outdir, "review.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\n  wrote {md_path}")
    print("\n  The CSVs have empty REVIEW and ANNOTATOR_NOTE columns. Asking")
    print("  for a judgement per row on these is also the cheapest way to get")
    print("  a second pass at the labels, which is what an agreement estimate")
    print("  needs. 'likely_truncated' rows are a data problem, not a label")
    print("  problem — worth separating before sending.")


if __name__ == "__main__":
    main()