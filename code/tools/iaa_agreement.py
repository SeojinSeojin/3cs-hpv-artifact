#!/usr/bin/env python3
"""
iaa_agreement.py - agreement between coder 1, coder 2 and the LLMs on the
hesitant signal (confidence -1 / complacency +1 = hesitant; anything else,
blank included, = not hesitant).

LLM labels come from one of two places:
  --entries results/entries_matched.csv   labels from the pipeline (step 5)
  --score                                 score the posts here, on the GPU,
                                          with the main prompt (M1_definition)
                                          and matched thresholds from --preds

Each model's label is at its matched threshold, as in the analysis. ENSEMBLE
is hesitant when at least half of the models say so.

Train / test: the 3Cs gold set (542 posts) is where prompts and thresholds were
chosen; these double-coded posts are the held-out test set. test_eval.csv
reports, per model and reference (each coder, and posts both agree on): AUC
(threshold-free, next to the gold-set AUC), precision / recall / F1 at the
gold-set thresholds, and the predicted vs true hesitant rate, which is what
the prevalence analysis relies on.

USAGE (from the artifact root, after `source env.sh`)
  python code/tools/iaa_agreement.py --coders coder1.xlsx coder2.xlsx --score
  python code/tools/iaa_agreement.py --coders coder1.xlsx coder2.xlsx --entries results/entries_matched.csv
  python code/tools/iaa_agreement.py --coders both.xlsx --score     # one file, two sheets
"""
import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd

# find code/common without env.sh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))

AXES = {"confidence": -1, "complacency": 1}       # hesitant pole
MODELS = ["microsoft/Phi-4-mini-instruct", "google/gemma-4-E4B-it",
          "Qwen/Qwen3.5-9B", "openai/gpt-oss-20b"]
MAX_CHARS = 3000
short = lambda m: str(m).split("/")[-1]


# ----------------------------------------------------------------- coders
def load_coders(paths, names):
    if len(paths) == 1:
        sheets = list(pd.read_excel(paths[0], sheet_name=None).values())[:2]
    else:
        sheets = [pd.read_excel(p) for p in paths]
    out, body = {}, None
    for name, d in zip(names, sheets):
        find = lambda k: next(c for c in d.columns if str(c).strip().lower().startswith(k))
        ids = d[find("entry_id")].astype(str).str.strip()
        lab = pd.DataFrame(index=ids)
        for ax, pole in AXES.items():
            v = pd.to_numeric(d[find(ax)], errors="coerce").to_numpy()
            lab[ax] = (v == pole).astype(int)
        out[name] = lab
        if body is None:
            body = pd.Series(d[find("body")].fillna("").astype(str).to_numpy(), index=ids)
    return out, body


# ----------------------------------------------------------------- LLM labels
def from_entries(path, ids):
    e = pd.read_csv(path, low_memory=False)
    e["item_id"] = e.item_id.astype(str)
    if "label_source" in e:
        e = e[e.label_source != "human"]
    e = e[e.item_id.isin(ids)]
    out, prob = {}, {}
    for m, g in e.groupby("model"):
        g = g.drop_duplicates("item_id").set_index("item_id")
        out[short(m)] = pd.DataFrame({ax: g[f"pred_{ax}"].astype(int) for ax in AXES})
        prob[short(m)] = pd.DataFrame({ax: g[f"p_{ax}"].astype(float) for ax in AXES})
    miss = len(set(ids) - set(e.item_id))
    if miss:
        print(f"  WARNING: {miss} coded posts are not in {path} (not in the final corpus?)")
    return out, prob, True


def matched_thresholds(preds_path):
    if not preds_path or not os.path.exists(preds_path):
        return None
    p = pd.read_csv(preds_path)
    p = p[p.method == "M1_definition"]
    thr = {}
    for (ax, m), g in p.groupby(["axis", "model"]):
        if ax in AXES:
            g = g.drop_duplicates("source_row")
            thr[(ax, short(m))] = float(np.quantile(g.score.astype(float), 1 - g.gold.astype(int).mean()))
    return thr


def score_here(body, models, preds_path, cache, batch_size, dry_run):
    from hesitancy_prompts import conditions
    thr = matched_thresholds(preds_path)
    if thr is None:
        print(f"  WARNING: {preds_path} not found; using 0.5 instead of matched thresholds. "
              f"Run step 3 first for labels that match the analysis.")
    done = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["entry_id", "model", "axis", "p"])
    done["entry_id"] = done.entry_id.astype(str)
    ids, texts = list(body.index), [t[:MAX_CHARS] for t in body.values]
    rows = [done]
    for m in models:
        todo = [ax for ax in AXES if not ((done.model == short(m)) & (done.axis == ax)).any()]
        if not todo:
            print(f"  [{short(m)}] cached")
            continue
        print(f"  [{short(m)}] scoring {len(ids)} posts on {todo}")
        if dry_run:
            scorer = None
        else:
            import run_hesitancy as rh
            scorer = rh.LLMScorer(m, batch_size=batch_size)
        for ax in todo:
            q = conditions("M1_definition", "llm", ax)[0]["text"]
            if dry_run:
                p = np.random.default_rng(abs(hash((m, ax))) % 2**32).random(len(ids))
            else:
                p = [r["p"] for r in scorer.score([(t, q) for t in texts])]
            rows.append(pd.DataFrame({"entry_id": ids, "model": short(m), "axis": ax, "p": p}))
        pd.concat(rows, ignore_index=True).to_csv(cache, index=False)
        if scorer is not None:
            del scorer
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    s = pd.concat(rows, ignore_index=True)
    s["entry_id"] = s.entry_id.astype(str)
    out, prob = {}, {}
    for m, g in s[s.entry_id.isin(ids)].groupby("model"):
        lab, pr = pd.DataFrame(index=ids), pd.DataFrame(index=ids)
        for ax in AXES:
            gg = g[g.axis == ax].set_index("entry_id").p.reindex(ids)
            t = thr.get((ax, m), 0.5) if thr else 0.5
            lab[ax] = (gg > t).astype(int)
            pr[ax] = gg
        out[m], prob[m] = lab, pr
    return out, prob, thr is not None


# ----------------------------------------------------------------- metrics
def kappa(a, b):
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def ac1(a, b):
    po = np.mean(a == b)
    pi = (np.mean(a) + np.mean(b)) / 2
    pe = 2 * pi * (1 - pi)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def gold_auc(preds_path):
    """AUC of each model on the gold (train) set, M1_definition."""
    if not preds_path or not os.path.exists(preds_path):
        return {}
    from sklearn.metrics import roc_auc_score
    p = pd.read_csv(preds_path)
    p = p[p.method == "M1_definition"]
    out = {}
    for (ax, m), g in p.groupby(["axis", "model"]):
        g = g.drop_duplicates("source_row")
        if ax in AXES and g.gold.nunique() == 2:
            out[(ax, short(m))] = float(roc_auc_score(g.gold.astype(int), g.score.astype(float)))
    return out


def test_eval(human, names, llm, prob, ids, gold_thr, preds_path, n_boot=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    ga = gold_auc(preds_path)
    h1, h2 = [human[n].reindex(ids) for n in names]
    rows = []
    for ax in AXES:
        refs = {names[0]: h1[ax], names[1]: h2[ax], "agreed": h1[ax].where(h1[ax] == h2[ax])}
        for rname, ref in refs.items():
            ref = ref.dropna().astype(int)
            for m in llm:
                y = ref.to_numpy()
                yhat = llm[m][ax].reindex(ref.index).astype(int).to_numpy()
                sc = prob[m][ax].reindex(ref.index).astype(float).to_numpy()
                ok = np.isfinite(sc)
                auc = roc_auc_score(y[ok], sc[ok]) if len(np.unique(y[ok])) == 2 else np.nan
                aucs, diffs = [], []
                for _ in range(n_boot):
                    i = rng.integers(0, len(y), len(y))
                    diffs.append(yhat[i].mean() - y[i].mean())
                    j = i[ok[i]]
                    if len(np.unique(y[j])) == 2:
                        aucs.append(roc_auc_score(y[j], sc[j]))
                tp = int(((yhat == 1) & (y == 1)).sum())
                prec = tp / max(int(yhat.sum()), 1)
                rec = tp / max(int(y.sum()), 1)
                rows.append(dict(
                    axis=ax, reference=rname, model=m, n=len(y), n_hesitant=int(y.sum()),
                    auc_gold=ga.get((ax, m), np.nan), auc_test=auc,
                    auc_lo=np.percentile(aucs, 2.5) if aucs else np.nan,
                    auc_hi=np.percentile(aucs, 97.5) if aucs else np.nan,
                    precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                    true_rate=y.mean(), pred_rate=yhat.mean(), rate_diff=yhat.mean() - y.mean(),
                    rate_diff_lo=np.percentile(diffs, 2.5), rate_diff_hi=np.percentile(diffs, 97.5),
                    thresholds="gold" if gold_thr else "0.5 (no gold thresholds)"))
    return pd.DataFrame(rows)


def write_markdown(R, T, human, names, ids, path):
    """Plain-language summary tables, ready to paste into Word."""
    f2 = lambda v: "" if pd.isna(v) else f"{v:.2f}"
    pct = lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%"
    ko = {"confidence": "Confidence", "complacency": "Complacency"}
    hes = {"confidence": "does not trust the vaccine's safety or effectiveness (-1)",
           "complacency": "sees HPV as low risk or vaccination as unnecessary (+1)"}
    L = ["# Test set results (100 double-coded posts)", "",
         "The thresholds set on the 542-post gold set were applied unchanged to 100 new posts. "
         "Each axis is compared as hesitant vs not hesitant only (blank or the opposite direction = not hesitant).", "",
         "**Terms**", "",
         "- Agreement: share of posts where the two raters made the same call",
         "- Kappa: agreement after removing what chance alone would produce; 0 = chance, 1 = perfect. "
         "It runs low when hesitant posts are rare, even if raw agreement is high",
         "- AC1 (Gwet): same purpose as kappa, but stable when hesitant posts are rare",
         "- Model ensemble: hesitant if at least 2 of the 4 models say so", ""]
    for ax in AXES:
        h1, h2 = (human[n].reindex(ids)[ax] for n in names)
        L += [f"## {ko[ax]}", "", f"Hesitant signal: {hes[ax]}", ""]
        r = R[R.axis == ax]
        hh = r[r.kind == "human-human"].iloc[0]
        rows = [["Coder 1 vs Coder 2", f2(hh.agreement), f2(hh.kappa), f2(hh.gwet_ac1)]]
        for n in names:
            e = r[r.pair == f"{n} vs ENSEMBLE"]
            if len(e):
                e = e.iloc[0]
                rows.append([f"{n.replace('coder', 'Coder ')} vs model ensemble", f2(e.agreement), f2(e.kappa), f2(e.gwet_ac1)])
        hl = r[r.kind == "human-LLM"][["agreement", "kappa", "gwet_ac1"]].mean()
        rows.append(["Coders vs each model (mean)", f2(hl.agreement), f2(hl.kappa), f2(hl.gwet_ac1)])
        L += ["**Table 1. Agreement**", "",
              pd.DataFrame(rows, columns=["Comparison", "Agreement", "Kappa", "AC1"]).to_markdown(index=False), ""]
        t = T[(T.axis == ax) & (T.reference.isin(names))]
        rate = [["Coder 1", pct(h1.mean()), "", ""], ["Coder 2", pct(h2.mean()), "", ""]]
        for m in t.model.unique():
            a = t[(t.model == m) & (t.reference == names[0])].iloc[0]
            b = t[(t.model == m) & (t.reference == names[1])].iloc[0]
            ok = lambda x: "matches" if x.rate_diff_lo <= 0 <= x.rate_diff_hi else ("too high" if x.rate_diff_lo > 0 else "too low")
            rate.append(["Model ensemble" if m == "ENSEMBLE" else m, pct(a.pred_rate), ok(a), ok(b)])
        L += ["**Table 2. Hesitant rate** ('matches' = not statistically different from that coder)", "",
              pd.DataFrame(rate, columns=["", "Hesitant rate", "vs Coder 1", "vs Coder 2"]).to_markdown(index=False), ""]
        auc = []
        for m in [x for x in t.model.unique() if x != "ENSEMBLE"]:
            a = t[(t.model == m) & (t.reference == names[0])].iloc[0]
            b = t[(t.model == m) & (t.reference == names[1])].iloc[0]
            auc.append([m, f2(a.auc_gold), f2(a.auc_test), f2(b.auc_test)])
        L += ["**Table 3. Model performance (AUC, closer to 1 is better)**: gold set vs test set", "",
              pd.DataFrame(auc, columns=["Model", "Gold (542)", "Test vs Coder 1", "Test vs Coder 2"]).to_markdown(index=False), ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coders", nargs="+", required=True, help="two xlsx files, or one with two sheets")
    ap.add_argument("--names", nargs=2, default=["coder1", "coder2"])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--entries", help="results/entries_matched.csv from step 5")
    src.add_argument("--score", action="store_true", help="score the coded posts with the LLMs here")
    ap.add_argument("--preds", default="results/llm/predictions.csv", help="labelled-set run, for matched thresholds")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cache", default="results/iaa_llm_scores_cache.csv")
    ap.add_argument("--outdir", default="results/iaa")
    ap.add_argument("--dry-run", action="store_true", help="random scores, no GPU (pipeline check)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)

    human, body = load_coders(args.coders, args.names)
    ids = sorted(set.intersection(*[set(h.index) for h in human.values()]))
    body = body[~body.index.duplicated()].reindex(ids)
    print(f"{len(ids)} posts coded by both")

    llm, prob, gold_thr = from_entries(args.entries, ids) if args.entries else \
        score_here(body, args.models, args.preds, args.cache, args.batch_size, args.dry_run)
    if llm:
        votes = sum(l.reindex(ids) for l in llm.values())
        llm["ENSEMBLE"] = (votes >= len(llm) / 2).astype(int)
        prob["ENSEMBLE"] = sum(p.reindex(ids) for p in prob.values()) / len(prob)

    raters = {**{k: v.reindex(ids) for k, v in human.items()}, **{k: v.reindex(ids) for k, v in llm.items()}}
    names = list(raters)
    rows = []
    for ax in AXES:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                x, y = raters[a][ax], raters[b][ax]
                ok = x.notna() & y.notna()
                x, y = x[ok].astype(int).to_numpy(), y[ok].astype(int).to_numpy()
                kind = ("human-human" if a in human and b in human else
                        "human-LLM" if (a in human) != (b in human) else "LLM-LLM")
                rows.append(dict(axis=ax, pair=f"{a} vs {b}", kind=kind, n=len(x),
                                 agreement=np.mean(x == y), kappa=kappa(x, y), gwet_ac1=ac1(x, y)))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(args.outdir, "agreement_pairs.csv"), index=False)

    # accuracy against posts both coders agree on
    acc = []
    h1, h2 = [human[n].reindex(ids) for n in args.names]
    for ax in AXES:
        agree = h1[ax] == h2[ax]
        ref = h1[ax][agree]
        for m, l in llm.items():
            p = l[ax].reindex(ref.index).dropna().astype(int)
            r = ref.reindex(p.index)
            tp = int(((p == 1) & (r == 1)).sum())
            acc.append(dict(axis=ax, model=m, n_agreed=len(r), hesitant_in_ref=int(r.sum()),
                            accuracy=float((p == r).mean()), kappa=kappa(r.to_numpy(), p.to_numpy()),
                            recall=tp / max(int(r.sum()), 1), precision=tp / max(int(p.sum()), 1)))
    A = pd.DataFrame(acc)
    A.round(3).to_csv(os.path.join(args.outdir, "llm_vs_human_consensus.csv"), index=False)

    lab = pd.concat({k: v for k, v in raters.items()}, axis=1)
    lab.columns = [f"{ax}_{r}" for r, ax in lab.columns]
    lab.insert(0, "body", body)
    lab.reset_index(names="entry_id").to_csv(os.path.join(args.outdir, "labels_all_raters.csv"), index=False)

    T = test_eval(human, args.names, llm, prob, ids, gold_thr, args.preds)
    T.round(3).to_csv(os.path.join(args.outdir, "test_eval.csv"), index=False)
    write_markdown(R, T, human, args.names, ids, os.path.join(args.outdir, "test_report.md"))

    pd.set_option("display.width", 200)
    for ax in AXES:
        print(f"\n=== {ax}: hesitant signal (hesitant = {AXES[ax]:+d}) ===")
        s = R[R.axis == ax]
        print(s[["pair", "kind", "n", "agreement", "kappa", "gwet_ac1"]].round(3).to_string(index=False))
        print("\n  mean by kind:")
        print(s.groupby("kind")[["agreement", "kappa", "gwet_ac1"]].mean().round(3).to_string())
    print("\n=== LLM vs posts both coders agree on ===")
    print(A.round(3).to_string(index=False))
    print("\n=== TEST SET: gold-set thresholds applied to the held-out posts ===")
    if not gold_thr:
        print("  !! no gold-set thresholds (results/llm/predictions.csv missing): AUC is valid,")
        print("     precision / recall / rates below use 0.5 and are NOT the test of the analysis thresholds")
    for ax in AXES:
        t = T[T.axis == ax]
        print(f"\n  {ax}")
        print(t[["reference", "model", "n", "n_hesitant", "auc_gold", "auc_test", "auc_lo", "auc_hi",
                 "precision", "recall", "f1", "true_rate", "pred_rate", "rate_diff",
                 "rate_diff_lo", "rate_diff_hi"]].round(3).to_string(index=False))
    print("\n  auc_gold = same model on the 542-post gold set; rate_diff = predicted minus true")
    print("  hesitant rate (95% bootstrap CI). A CI that covers 0 means the gold-set threshold")
    print("  reproduces the rate on unseen posts, which is what the prevalence analysis needs.")
    print(f"\nwrote {args.outdir}/agreement_pairs.csv, llm_vs_human_consensus.csv, labels_all_raters.csv, test_eval.csv, test_report.md")
    print("Read: if human-LLM agreement is close to human-human, the models label at about human level.")


if __name__ == "__main__":
    main()