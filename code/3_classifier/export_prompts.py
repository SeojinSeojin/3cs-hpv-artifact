#!/usr/bin/env python3
"""
export_prompts.py — every prompt the models saw, as one document.

Reads the prompts from the same code the experiment runs (hesitancy_prompts,
the scorer system prompts), so what this prints cannot drift from what was
actually sent. Hand-copying prompts into a report is how a reviewer ends up
reading a version nobody ran.

USAGE
    python export_prompts.py > prompts.md
    python export_prompts.py --exemplars exemplars.csv > prompts.md
"""
import argparse
import os
import sys

from hesitancy_prompts import CS, conditions
from run_hesitancy import LLM_SYSTEM, HESITANCY_POLE

LABELS = {
    "M1_naive": ("M1 naive", "One short question per axis, no definition."),
    "M1_definition": ("M1 definition",
                      "One question per axis that spells out the construct."),
    "M2_facets": ("M2 facets",
                  "The construct split into separate facet questions, each "
                  "asked on its own. A post counts as hesitant if any facet "
                  "is answered Yes (OR), unless another aggregation is named."),
    "M3_rubric": ("M3 rubric",
                  "The definition plus every facet listed as a checklist in a "
                  "single question. Run with step-by-step reasoning and the "
                  "expert-written examples."),
}


def quote(t):
    return "\n".join("> " + ln if ln.strip() else ">" for ln in t.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exemplars", default=None,
                    help="also list the worked examples used in the CoT runs")
    args = ap.parse_args()

    try:
        from cot_scorer import COT_SYSTEM
    except Exception:
        COT_SYSTEM = None

    out = ["# Prompts used in each method", "",
           "Generated from the experiment code, so this is exactly what the "
           "models received. Each question is asked about one post at a time "
           "and answered Yes or No; the probability of Yes is the model's "
           "score. Yes always means *hesitancy present* on that axis.", "",
           "## Instructions given to the model", "",
           "**Methods M1 and M2** (answer immediately, one word):", "",
           quote(LLM_SYSTEM), ""]
    if COT_SYSTEM:
        out += ["**Reasoning runs** (M3, and the reasoning versions of M1):",
                "", quote(COT_SYSTEM), ""]
    out += ["The post is then given between triple quotes, followed by the "
            "question below.", ""]

    for c in CS:
        out += [f"## {c.capitalize()}", "",
                f"Hesitant pole in the gold labels: {HESITANCY_POLE[c]:+d}.", ""]
        for meth, (title, blurb) in LABELS.items():
            try:
                conds = conditions(meth, "llm", c)
            except Exception as e:
                out += [f"### {title}", "", f"_not available: {e}_", ""]
                continue
            out += [f"### {title}", "", blurb, ""]
            if len(conds) == 1:
                out += [quote(conds[0]["text"]), ""]
            else:
                for k, q in enumerate(conds, 1):
                    name = q.get("name", "").replace("_", " ")
                    out += [f"**Facet {k} — {name}**", "", quote(q["text"]), ""]

    if args.exemplars and os.path.exists(args.exemplars):
        from csv_io import read_csv_any
        ex = read_csv_any(args.exemplars)
        ex = ex[ex["post_text"].notna() & ex["rationale"].notna()]
        out += ["## Worked examples used in the reasoning runs", "",
                "Shown before the post, with the question first. Label is the "
                "raw axis value as annotated.", ""]
        for c in CS:
            g = ex[ex["axis"] == c]
            if not len(g):
                continue
            out += [f"### {c.capitalize()}", ""]
            for _, r in g.iterrows():
                hes = int(float(r["label"])) == HESITANCY_POLE[c]
                out += [f"**Row {int(r['source_row'])}** — label "
                        f"{int(float(r['label'])):+d} "
                        f"({'hesitant' if hes else 'not hesitant'})", "",
                        quote(str(r["post_text"])[:600]), "",
                        f"*Rationale:* {str(r['rationale']).strip()}", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()