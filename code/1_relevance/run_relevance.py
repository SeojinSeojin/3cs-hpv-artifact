#!/usr/bin/env python3
"""
run_relevance.py - score whether a post is about the HPV vaccine.

Uses the same LLMScorer as the hesitancy runs (prefilled Yes/No, P(Yes) read
from the next-token distribution, same answer forcing per model family), so
relevance scores are produced exactly the way the 3Cs scores were.

Agreed criterion (with the annotator): a post is relevant if it is about HPV
in any way (infection, testing, warts, cancer, or the vaccine). R3_hpv_broad
asks exactly that and is the default. The other prompts stay available for
comparison only:
  R1_naive       one short question
  R2_definition  HPV vaccine, with explicit include / exclude rules
  R3_hpv_broad   anything about HPV (infection, warts, cancer, vaccine)
  R4_3cs_scope   vaccine, or HPV risk/spread/cancer link (what complacency is about)
If R3 wins on the labels, the labels mean "about HPV", not "about the vaccine".

Labelled file: one row per post, a text column and a 0/1 relevance column.
Text can also be pulled from hpv_all.xlsx by entry_id.

USAGE
  python run_relevance.py --gold relevance_gold.csv
  python run_relevance.py --gold relevance_gold.xlsx --models microsoft/Phi-4-mini-instruct
  python run_relevance.py --gold relevance_gold.csv --dry-run      # no GPU, random scores
  python run_relevance.py --corpus hpv_all.xlsx                   # full corpus, agreed prompt
  python run_relevance.py --gold relevance_gold.csv --prompts R3_hpv_broad R1_naive  # compare
"""
import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd

MAX_CHARS = 3000   # same as the hesitancy runs

REL_SYSTEM = (
    "You are a careful annotator screening Reddit posts for a public-health "
    "study. You answer one yes/no question about a single post. Judge only "
    "what the post itself says or clearly implies. Answer with exactly one "
    "word: Yes or No."
)

PROMPTS = {
    "R1_naive": "Is this post about the HPV vaccine?",
    "R2_definition": (
        "Does this post discuss the HPV vaccine? Answer Yes if it talks about "
        "HPV vaccination in any way: whether to get it or give it to a child, "
        "its safety, side effects, effectiveness, cost or access, "
        "recommendations, mandates, or personal experiences with it. Brand "
        "names such as Gardasil or Cervarix count, and so does \"the vaccine\" "
        "or \"the shot\" when the post is clearly about HPV. Answer No if the "
        "post is only about HPV infection, testing, warts or their treatment, "
        "or cancer, without mentioning vaccination. Also answer No if it is "
        "about other vaccines (for example COVID-19 or flu) or vaccines in "
        "general without referring to HPV."
    ),
    "R4_3cs_scope": (
        "Is this post relevant to HPV vaccination decisions? Answer Yes if it "
        "discusses the HPV vaccine (including Gardasil, Cervarix, or \"the "
        "vaccine\" or \"the shot\" when HPV is the topic), OR if it discusses "
        "HPV itself in a way that bears on whether vaccination is worthwhile: "
        "how common or serious HPV is, how it spreads, or whether it causes "
        "cancer. Answer No if HPV and its vaccine are not part of the topic, "
        "for example posts only about COVID-19, flu or other vaccines, or "
        "about unrelated subjects. Also answer No if the post is only a "
        "personal account of treating warts or an existing infection, with "
        "no bearing on HPV risk or vaccination."
    ),
    "R3_hpv_broad": (
        "Is this post about HPV (human papillomavirus) in any way, including "
        "HPV infection, testing, related conditions such as warts or cervical "
        "cancer, or the HPV vaccine? Answer No if HPV is not part of the "
        "topic, for example a post only about COVID-19 vaccines or vaccines "
        "in general."
    ),
}

DEFAULT_PROMPT = "R3_hpv_broad"

TEXT_COLS = ["body_clean", "body", "text", "post_text", "post"]
LABEL_COLS = ["relevant", "relevance", "is_relevant", "label", "gold"]
POS = {"1", "1.0", "yes", "y", "relevant", "true", "r", "related"}
NEG = {"0", "0.0", "no", "n", "irrelevant", "not relevant", "false", "i",
       "unrelated", "-1", "-1.0"}


def read_table(path, sheet=None):
    if path.lower().endswith((".xlsx", ".xls", ".xlsm")):
        return pd.read_excel(path, sheet_name=sheet or 0)
    from csv_io import read_csv_any
    return read_csv_any(path)


def pick(df, wanted, given):
    if given:
        if given not in df.columns:
            sys.exit(f"column {given!r} not found. columns: {list(df.columns)}")
        return given
    low = {c.strip().lower(): c for c in df.columns}
    for w in wanted:
        if w in low:
            return low[w]
    return None


def load_gold(args):
    g = read_table(args.gold)
    lab = pick(g, LABEL_COLS, args.label_col)
    if lab is None:
        sys.exit(f"no relevance column found; pass --label-col. columns: {list(g.columns)}")
    txt = pick(g, TEXT_COLS, args.text_col)
    idc = pick(g, ["entry_id", "id", "item_id"], args.id_col)

    if txt is None:
        if idc is None:
            sys.exit("no text column and no entry_id to look it up; pass --text-col")
        x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
        body = dict(zip(x["entry_id"].astype(str), x["body"].fillna("").astype(str)))
        g["text"] = g[idc].astype(str).map(body)
        miss = g["text"].isna().sum()
        if miss:
            print(f"  WARNING: {miss} ids not found in {args.sheet}; dropped")
        g = g[g["text"].notna()]
        txt = "text"

    raw = g[lab].astype(str).str.strip().str.lower()
    bad = sorted(set(raw) - POS - NEG - {"nan", ""})
    if bad:
        sys.exit(f"unrecognised relevance values {bad}; use 1/0 or relevant/irrelevant")
    g = g[raw.isin(POS | NEG)].copy()
    g["relevant"] = raw[raw.isin(POS | NEG)].isin(POS).astype(int)
    g["text"] = g[txt].fillna("").astype(str)
    g = g[g["text"].str.strip() != ""]
    g["entry_id"] = g[idc].astype(str) if idc else [f"row{i}" for i in range(len(g))]
    g = g.drop_duplicates("entry_id")
    print(f"labelled set: {len(g)} posts, relevant {g.relevant.sum()}, "
          f"irrelevant {(1 - g.relevant).sum()}")
    return g[["entry_id", "text", "relevant"]].reset_index(drop=True)


def load_corpus(args):
    """Posts to score for relevance. A csv (e.g. to_judge.csv from
    build_final.py) is scored as given; the xlsx sheet drops `i` rows, as
    before."""
    if args.corpus.lower().endswith(".csv"):
        from csv_io import read_csv_any
        x = read_csv_any(args.corpus)
    else:
        x = pd.read_excel(args.corpus, sheet_name=args.sheet_name)
        irr = next((c for c in x.columns if "irrelevant" in c.lower()), None)
        if irr:
            x = x[x[irr].fillna("").astype(str).str.strip().str.lower() != "i"]
    x["text"] = x["body"].fillna("").astype(str)
    x = x[x["text"].str.strip() != ""].drop_duplicates("entry_id")
    x["entry_id"] = x["entry_id"].astype(str)
    x["relevant"] = np.nan
    print(f"corpus: {len(x)} posts")
    return x[["entry_id", "text", "relevant"]].reset_index(drop=True)


def add_parent(data, args):
    """Prepend the parent comment's text, when the sheet records one.

    Annotators judged comments inside their thread; the model otherwise sees
    a reply like "my son gets his second shot next week" with no topic at all.
    parent_comment_id has no t1_ prefix while entry_id does.
    """
    x = pd.read_excel(args.sheet, sheet_name=args.sheet_name)
    x["entry_id"] = x["entry_id"].astype(str)
    body = dict(zip(x["entry_id"], x["body"].fillna("").astype(str)))
    pc = next((c for c in x.columns if c.strip().lower() == "parent_comment_id"), None)
    if pc is None:
        print("  no parent_comment_id column; --with-parent has no effect")
        return data
    par = x[pc].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    par = par.where(~par.isin(["", "nan", "None"]))
    parent_of = dict(zip(x["entry_id"], ("t1_" + par).where(par.notna())))
    out, n = [], 0
    for eid, t in zip(data["entry_id"], data["text"]):
        ptxt = body.get(parent_of.get(eid) or "", "")
        if ptxt.strip():
            n += 1
            t = ("This post is a reply. The comment it replies to says:\n"
                 f"\"{ptxt[:1000]}\"\n\nThe post itself:\n{t}")
        out.append(t)
    data = data.copy()
    data["text"] = out
    print(f"  parent context added to {n}/{len(data)} posts")
    return data


def make_scorer(model_id, args):
    import run_hesitancy as rh

    class RelevanceScorer(rh.LLMScorer):
        """Same readout as the hesitancy scorer, different system prompt."""
        def _prompt(self, post, question):
            saved = rh.LLM_SYSTEM
            rh.LLM_SYSTEM = REL_SYSTEM
            try:
                return super()._prompt(post, question)
            finally:
                rh.LLM_SYSTEM = saved

    return RelevanceScorer(model_id, batch_size=args.batch_size,
                           load_4bit=args.load_4bit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", help="labelled relevance file (csv/xlsx)")
    ap.add_argument("--corpus", help="score every post in this sheet instead")
    ap.add_argument("--text-col"); ap.add_argument("--label-col"); ap.add_argument("--id-col")
    ap.add_argument("--sheet", default="hpv_all.xlsx")
    ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--prompts", nargs="*", default=[DEFAULT_PROMPT],
                    help=f"default {DEFAULT_PROMPT} (the agreed criterion); "
                         f"choose from {list(PROMPTS)}")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--outdir", default="results/relevance")
    ap.add_argument("--with-parent", action="store_true",
                    help="prepend the parent comment (when recorded) as context")
    ap.add_argument("--dry-run", action="store_true",
                    help="random scores, no model; checks the pipeline end to end")
    args = ap.parse_args()

    if not (args.gold or args.corpus):
        ap.error("pass --gold or --corpus")
    bad = set(args.prompts) - set(PROMPTS)
    if bad:
        sys.exit(f"unknown prompts {bad}; choose from {list(PROMPTS)}")

    if args.models is None:
        from models import DEFAULT_SWEEP
        args.models = DEFAULT_SWEEP

    data = load_corpus(args) if args.corpus else load_gold(args)
    tag = "corpus" if args.corpus else "gold"
    if args.with_parent:
        data = add_parent(data, args)
        tag += "_ctx"
    os.makedirs(args.outdir, exist_ok=True)
    texts = [t[:MAX_CHARS] for t in data["text"]]
    if tag.startswith("gold"):   # written first, so evaluation works even if a model crashes later
        data[["entry_id", "relevant", "text"]].to_csv(
            os.path.join(args.outdir, "gold_used.csv"), index=False)

    for model_id in args.models:
        short = model_id.split("/")[-1]
        out = os.path.join(args.outdir, f"{tag}_{short}.csv")
        done = set()
        if os.path.exists(out):
            done = set(pd.read_csv(out)["prompt"].unique())
        todo = [p for p in args.prompts if p not in done]
        if not todo:
            print(f"[{short}] already scored, skipping ({out})")
            continue

        print(f"\n[{short}] prompts: {todo}")
        if args.dry_run:
            scorer = None
        else:
            scorer = make_scorer(model_id, args)

        frames = []
        for pid in todo:
            if args.dry_run:
                rng = np.random.default_rng(abs(hash((short, pid))) % 2**32)
                y = data["relevant"].fillna(0).to_numpy()
                p = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
                res = [{"p": float(v), "answer_mass": 0.9} for v in p]
            else:
                res = scorer.score([(t, PROMPTS[pid]) for t in texts])
            f = data[["entry_id", "relevant"]].copy()
            f["model"] = short
            f["prompt"] = pid
            f["p"] = [r["p"] for r in res]
            f["answer_mass"] = [r["answer_mass"] for r in res]
            frames.append(f)
            mass = f["answer_mass"].mean()
            msg = f"  {pid:<14} mean answer_mass {mass:.2f}"
            if mass < 0.5:
                msg += "   <-- LOW: readout position wrong, scores are junk"
            if tag.startswith("gold") and f.relevant.nunique() == 2:
                from sklearn.metrics import roc_auc_score
                msg += f"   AUC {roc_auc_score(f.relevant, f.p):.3f}"
            print(msg)

        new = pd.concat(frames, ignore_index=True)
        if os.path.exists(out):
            new = pd.concat([pd.read_csv(out), new], ignore_index=True)
        new.to_csv(out, index=False)
        print(f"  wrote {out}")

        if scorer is not None:
            del scorer
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    if tag.startswith("gold"):
        print(f"\nnext: python relevance_eval.py --rundir {args.outdir}")


if __name__ == "__main__":
    main()
