#!/usr/bin/env python3
"""
make_summary.py — the method ladder as one readable table per metric.

Each cell shows the value and how it moved against the rung it builds on:

    M1 definition   vs M1 naive       effect of writing a definition
    M2 facets       vs M1 definition  effect of decomposing into facets
    M1 def + CoT    vs M1 definition  effect of reasoning + expert examples,
                                      question held fixed
    M3 rubric       vs M1 definition  effect of the rubric prompt with CoT

Arrows only appear outside a +/- NOISE band, because a +0.004 is not a
result and printing it green invites reading it as one.

CoT columns are filled only for --cot-models: models whose CoT run is known
good. Anything else shows "—" rather than a number from a broken run.

USAGE
    python make_summary.py --llm results/llm --cot results/cot \\
        --cot-models Phi-4-mini-instruct gemma-4-E4B-it > summary.md
"""
import argparse
import os
import sys

import pandas as pd

NOISE = 0.01

COLS = [  # (label, source, method, compare-against label)
    ("M1 naive",      "llm", "M1_naive",      None),
    ("M1 definition", "llm", "M1_definition", "M1 naive"),
    ("M2 facets",     "llm", "M2_facets",     "M1 definition"),
    ("M1 def + CoT",  "cot", "M1_definition", "M1 definition"),
    ("M3 rubric",     "cot", "M3_rubric",     "M1 definition"),
]


def load(rundir):
    p = os.path.join(rundir, "results.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    d["model"] = d["model"].astype(str).str.split("/").str[-1]
    return d


def cell(v, ref):
    if pd.isna(v):
        return "—"
    if ref is None or pd.isna(ref):
        return f"{v:.3f}"
    dlt = v - ref
    if abs(dlt) < NOISE:
        return f"{v:.3f} ·"
    return f"{v:.3f} {'▲' if dlt > 0 else '▼'}{abs(dlt):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="results/llm")
    ap.add_argument("--cot", default="results/cot")
    ap.add_argument("--cot-models", nargs="*", default=[],
                    help="short model names whose CoT results are valid")
    args = ap.parse_args()

    src = {"llm": load(args.llm), "cot": load(args.cot)}
    if src["llm"] is None:
        sys.exit(f"missing {args.llm}/results.csv")
    if src["cot"] is not None:
        src["cot"] = src["cot"][src["cot"]["model"].isin(args.cot_models)]
    use_cot = src["cot"] is not None and len(src["cot"])
    cols = [c for c in COLS if c[1] == "llm" or use_cot]

    def val(source, method, axis, model, metric):
        d = src[source]
        if d is None:
            return float("nan")
        r = d[(d.method == method) & (d.axis == axis) & (d.model == model)]
        return float(r[metric].iloc[0]) if len(r) else float("nan")

    out = [
        "Each value is compared with the rung it builds on "
        "(definition vs naive, facets / CoT / rubric vs definition).",
        f"▲ / ▼ = moved by at least {NOISE:.2f}; · = within ±{NOISE:.2f}, "
        "i.e. no change worth reading.", ""]
    if use_cot:
        out += ["CoT columns: " + ", ".join(args.cot_models) + " only. "
                "The other models' CoT runs are being redone and are left "
                "blank rather than reported. CoT arms are evaluated on 4 "
                "fewer posts per axis (the expert examples are held out).",
                ""]

    for metric, title in [("roc_auc", "ROC-AUC (threshold-free)"),
                          ("macro_f1", "Macro-F1 (at the default 0.5 cut)")]:
        out += [f"## {title}", ""]
        for axis in ["confidence", "complacency", "convenience"]:
            models = sorted(src["llm"][src["llm"].axis == axis].model.unique())
            if not models:
                continue
            out += [f"### {axis}", "",
                    "| model | " + " | ".join(c[0] for c in cols) + " |",
                    "|---|" + "---|" * len(cols)]
            for m in models:
                vals = {c[0]: val(c[1], c[2], axis, m, metric) for c in cols}
                row = [cell(vals[c[0]], vals.get(c[3]) if c[3] else None)
                       for c in cols]
                out.append(f"| {m} | " + " | ".join(row) + " |")
            out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()