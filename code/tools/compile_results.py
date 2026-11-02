#!/usr/bin/env python3
"""
compile_results.py - every result in one self-contained HTML file (figures
embedded), for sharing. Numbers and figures only; no interpretation.
Open it in a browser; File > Print > Save as PDF gives a PDF.

USAGE (artifact root)
  python code/tools/compile_results.py                       # ENSEMBLE analyses
  python code/tools/compile_results.py --analysis all        # all four models + ENSEMBLE
"""
import argparse
import base64
import glob
import html
import os
import re
from datetime import date

import pandas as pd

CSS = """
body{font-family:Arial,Helvetica,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px;color:#222;line-height:1.45}
h1{font-size:24px}h2{font-size:19px;border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:36px}
h3{font-size:15px;margin-top:22px}table{border-collapse:collapse;margin:8px 0 16px;font-size:13px}
th,td{border:1px solid #ccc;padding:4px 8px;text-align:right}th{background:#f3f3f3}
td:first-child,th:first-child{text-align:left}pre{background:#f7f7f7;padding:10px;font-size:12px;
overflow-x:auto;white-space:pre}img{max-width:100%;border:1px solid #eee;margin:6px 0}
.note{color:#666;font-size:13px}.toc a{text-decoration:none}
@media print{h2{page-break-before:always}img,table,pre{page-break-inside:avoid}}
"""


def md_to_html(text):
    """Small markdown subset: headings, bullet lists, pipe tables, bold, code."""
    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            t = "<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
            for r in rows[1:]:
                t += "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
            out.append(t + "</table>")
            continue
        m = re.match(r"(#{1,4})\s+(.*)", ln)
        if m:
            lvl = min(len(m.group(1)) + 2, 4)       # nest under the section heading
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
        elif re.match(r"\s*[-*●]\s+", ln):
            items = []
            while i < len(lines) and re.match(r"\s*[-*●]\s+", lines[i]):
                items.append(f"<li>{inline(re.sub(r'^\s*[-*●]\s+', '', lines[i]))}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "\n".join(out)


def pre(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f"<pre>{html.escape(f.read().strip())}</pre>"


def img(path):
    with open(path, "rb") as f:
        b = base64.b64encode(f.read()).decode()
    return f'<p class="note">{html.escape(os.path.basename(path))}</p><img src="data:image/png;base64,{b}">'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--analysis", choices=["ensemble", "all"], default="ensemble")
    ap.add_argument("--out", default="results/hpv3cs_results.html")
    args = ap.parse_args()
    R = args.results
    suffix = "_ensemble" if args.analysis == "ensemble" else ""
    sections, missing = [], []

    def add(title, body):
        sections.append((title, body))

    def need(path):
        if os.path.exists(path):
            return True
        missing.append(path)
        return False

    # 1. data
    body = ""
    p = os.path.join(args.derived, "build_final_summary.txt")
    if need(p):
        body += "<h3>Final corpus (study period + relevance filter)</h3>" + pre(p)
    p = os.path.join(R, "length_stats.txt")
    if need(p):
        body += "<h3>Post length</h3>" + pre(p)
    add("1. Data", body)

    # 2. relevance
    p = os.path.join(R, "relevance", "relevance_report.md")
    if need(p):
        add("2. Relevance filter", md_to_html(open(p, encoding="utf-8").read()))

    # 3. labelled set
    p = os.path.join(R, "llm", "results.csv")
    if need(p):
        r = pd.read_csv(p)
        r = r[r.axis.isin(["confidence", "complacency"])]
        r["model"] = r.model.astype(str).str.split("/").str[-1]
        cols = [c for c in ["axis", "method", "model", "roc_auc", "macro_f1", "precision", "recall"] if c in r]
        t = r[cols].sort_values(["axis", "method", "model"]).round(3)
        add("3. Classifier on the labelled set (542 posts)",
            '<p class="note">M1_definition is the prompt used for the corpus.</p>' + t.to_html(index=False))

    # 4. test set
    p = os.path.join(R, "iaa", "test_report.md")
    if need(p):
        add("4. Held-out test set (100 double-coded posts)", md_to_html(open(p, encoding="utf-8").read()))

    # 5. prevalence
    p = os.path.join(R, "prevalence_comparison.csv")
    if need(p):
        pv = pd.read_csv(p)
        body = ""
        for ax in ["confidence", "complacency"]:
            s = pv[pv.axis == ax]
            for est in [e for e in ["matched", "raw", "rogan"] if e in s]:
                t = (s.pivot_table(index="model", columns="period", values=est) * 100).round(1)
                t = t[[c for c in ["PRE_COVID", "COVID", "POST_COVID"] if c in t]]
                body += f"<h3>{ax}: {est} (% hesitant)</h3>" + t.to_html()
        add("5. Hesitant rate by period (corpus, gold posts excluded)",
            '<p class="note">matched = threshold set so the predicted rate equals the true rate on the '
            'labelled set (used in the analyses); raw = F1-optimal threshold; rogan = Rogan-Gladen correction.</p>' + body)

    # 6. analyses
    A = os.path.join(R, "analysis" + suffix)
    body = ""
    for name, title in [("mix.txt", "Composition: crude vs standardized rates"),
                        ("groups.txt", "Collection category x period"),
                        ("ts.txt", "Monthly segmented regression"),
                        ("threads.txt", "Parent-reply association"),
                        ("threadnull.txt", "Parent-reply association vs same-subreddit/period null")]:
        p = os.path.join(A, name)
        if need(p):
            body += f"<h3>{title}</h3>" + pre(p)
    p = os.path.join(A, "thread_overlap.csv")
    if need(p):
        body += "<h3>Parent-reply association by lexical overlap</h3>" + pd.read_csv(p).round(3).to_html(index=False)
    add(f"6. Analyses ({'ENSEMBLE' if suffix else 'all models'})", body)

    # 7. figures
    F = os.path.join(R, "figs" + suffix)
    figs = sorted(glob.glob(os.path.join(F, "*.png")))
    if not figs:
        missing.append(F + "/*.png")
    order = ["_hesitant", "_pred_confidence", "_pred_complacency", ""]
    body = ""
    for key, label in [("_hesitant", "Any hesitancy"), ("_pred_confidence", "Confidence"),
                       ("_pred_complacency", "Complacency")]:
        fs = [f for f in figs if f.endswith(key + ".png")]
        if fs:
            body += f"<h3>{label}</h3>" + "".join(img(f) for f in fs)
    rest = [f for f in figs if not any(f.endswith(k + ".png") for k in order[:3])]
    if rest:
        body += "<h3>Other</h3>" + "".join(img(f) for f in rest)
    add("7. Figures", body)

    toc = "".join(f'<li><a href="#s{i}">{html.escape(t)}</a></li>' for i, (t, _) in enumerate(sections))
    doc = [f"<!doctype html><html><head><meta charset='utf-8'><title>HPV 3Cs results</title><style>{CSS}</style></head><body>",
           f"<h1>HPV vaccine hesitancy (WHO 3Cs) on Reddit: results</h1>",
           f"<p class='note'>Compiled {date.today().isoformat()}. Hesitant signal: confidence = -1, complacency = +1. "
           f"Model ensemble = hesitant if at least 2 of 4 models say so.</p>",
           f"<ul class='toc'>{toc}</ul>"]
    for i, (t, b) in enumerate(sections):
        doc.append(f'<h2 id="s{i}">{html.escape(t)}</h2>' + (b or "<p class='note'>(not available)</p>"))
    doc.append("</body></html>")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(doc))
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
    if missing:
        print("not found (skipped):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()