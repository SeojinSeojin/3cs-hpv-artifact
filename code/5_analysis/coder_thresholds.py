#!/usr/bin/env python3
"""
coder_thresholds.py - sensitivity of the period rates to whose labels set the
thresholds.

  annotator  main analysis: each model's matched threshold from the labelled set
  coder1/2   each model's threshold reset so that its hesitant rate on the
             100-entry test set equals that coder's rate:
             np.quantile(test-entry scores, 1 - coder hesitant rate)

Test-entry scores come from the corpus scoring run (--scores corpus, the
default and what the paper reports) or from the separate test-set scoring done
by code/tools/iaa_agreement.py --score (--scores cache). The 542 labelled
entries keep their human labels. The ensemble is hesitant on a dimension when
at least 2 of the 4 models are.

Output: crude rate (Wilson 95% CI) per period and pre- to post-COVID change,
crude and standardized to the pre-COVID subreddit mix, for every reference,
model and outcome.

USAGE (from the artifact root)
  python code/5_analysis/coder_thresholds.py --entries results/entries_matched.csv \
      --thresholds results/entries_matched_thresholds.csv \
      --coders data/labels/coder1.xlsx data/labels/coder2.xlsx --out results/analysis/coder_thresholds.csv
  # from the public release only
  python code/5_analysis/coder_thresholds.py --entries data/release/model_scores.csv \
      --thresholds data/release/thresholds.csv --coders data/release/labels_test_set.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

AX = {"confidence": -1, "complacency": 1}       # hesitant pole in the human labels
PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def read_xlsx(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def coder_rates(path, name=None):
    """Hesitant rate per dimension from one coder's sheet (xlsx), or from the
    released data/release/labels_test_set.csv (columns <name>_confidence, ...)."""
    if path.endswith(".csv"):
        d = pd.read_csv(path, dtype={"entry_id": str})
        d = d[["entry_id"] + [f"{name}_{ax}" for ax in AX]].rename(columns=lambda c: c.replace(f"{name}_", ""))
    else:
        d = read_xlsx(path)
    ids = d.entry_id.astype(str).str.strip()
    rates = {}
    for ax, pole in AX.items():
        col = next(c for c in d.columns if str(c).strip().lower().startswith(ax))
        rates[ax] = (pd.to_numeric(d[col], errors="coerce") == pole).mean()
    return ids, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="results/entries_matched.csv")
    ap.add_argument("--thresholds", default="results/entries_matched_thresholds.csv")
    ap.add_argument("--coders", nargs="+", default=["data/labels/coder1.xlsx", "data/labels/coder2.xlsx"],
                    help="two coder sheets (xlsx), or data/release/labels_test_set.csv")
    ap.add_argument("--scores", choices=["corpus", "cache"], default="corpus")
    ap.add_argument("--cache", default="results/iaa_llm_scores_cache.csv")
    ap.add_argument("--out", default="results/analysis/coder_thresholds.csv")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    e = pd.read_csv(args.entries, low_memory=False)
    e = e[e.model != "ENSEMBLE"]
    cache = None
    if args.scores == "cache":
        cache = pd.read_csv(args.cache)
        cache["entry_id"] = cache.entry_id.astype(str)

    rate, ids = {}, None
    paths = args.coders * 2 if len(args.coders) == 1 else args.coders
    for name, path in zip(["coder1", "coder2"], paths):
        ids, rate[name] = coder_rates(path, name)
    thr0 = pd.read_csv(args.thresholds).set_index(["model", "axis"]).threshold

    rows = []
    for ref in ["annotator", "coder1", "coder2"]:
        x = e.copy()
        hum = x.label_source == "human"
        for m in x.model.unique():
            for ax in AX:
                if ref == "annotator":
                    t = thr0[(m, ax)]
                else:
                    if args.scores == "corpus":
                        s = x[(x.model == m) & ~hum & x.item_id.astype(str).isin(ids)][f"p_{ax}"]
                    else:
                        s = cache[(cache.model == m.split("/")[-1]) & (cache.axis == ax)].p
                    t = np.quantile(s, 1 - rate[ref][ax])
                sel = (x.model == m) & ~hum
                x.loc[sel, f"pred_{ax}"] = (x.loc[sel, f"p_{ax}"] > t).astype(int)
        x["hesitant"] = x[["pred_confidence", "pred_complacency"]].max(axis=1)

        mod = x[~hum]
        ens = (mod.groupby("item_id")[["pred_confidence", "pred_complacency"]].sum() >= 2).astype(int)
        ens = ens.join(mod.drop_duplicates("item_id").set_index("item_id")[["period", "subreddit"]])
        h = x[hum].drop_duplicates("item_id").set_index("item_id")[["pred_confidence", "pred_complacency", "period", "subreddit"]]
        ens = pd.concat([ens, h])
        ens["hesitant"] = ens[["pred_confidence", "pred_complacency"]].max(axis=1)
        ens["model"] = "ENSEMBLE"
        allm = pd.concat([x, ens.reset_index(names="item_id")])

        for m, d in allm.groupby("model"):
            w = d[d.period == "PRE_COVID"].subreddit.value_counts(normalize=True)
            for col in ["pred_confidence", "pred_complacency", "hesitant"]:
                def std(p):
                    rr = d[d.period == p].groupby("subreddit")[col].mean()
                    cm = rr.index.intersection(w.index)
                    return (rr[cm] * w[cm]).sum() / w[cm].sum()
                cell = {}
                for p in PERIODS:
                    g = d[d.period == p]
                    k, n = g[col].sum(), len(g)
                    lo, hi = wilson(k, n)
                    cell[p] = f"{100*k/n:.1f} ({100*lo:.1f}-{100*hi:.1f})"
                pre = d[d.period == "PRE_COVID"][col].mean()
                post = d[d.period == "POST_COVID"][col].mean()
                rows.append(dict(reference=ref, model=m, outcome=col, **cell,
                                 change=round(100 * (post - pre), 1),
                                 change_std=round(100 * (std("POST_COVID") - std("PRE_COVID")), 1)))

    R = pd.DataFrame(rows)
    R.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(f"scores = {args.scores}; coder hesitant rates {rate}")
    print(R.to_string(index=False))
    print("\nranges across the four models x three references:")
    print(R[R.model != "ENSEMBLE"].groupby("outcome")[["change", "change_std"]].agg(["min", "max"]))


if __name__ == "__main__":
    main()
