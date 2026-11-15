#!/usr/bin/env python3
"""
test_set_v2.py - complacency test-set evaluation (100 entries) against five
references: coder1, coder2, coder3, consensus (coder 1 + 2), and the majority
of the three original coders.

Loading, label mapping, cached LLM scores and matched thresholds are reused
unchanged from iaa_agreement.py (imported by path, as iaa_either.py does).
Complacency +1 = hesitant; -1, 0 and blank = not hesitant. Each model is
labelled at its matched threshold from results/llm/predictions.csv; ENSEMBLE
is hesitant when at least 2 of the 4 models are (votes >= n_models / 2, as in
iaa_agreement.py).

Nothing is scored. If any model/axis block is missing from the score cache the
script stops; no model is ever loaded, so this runs on CPU.

Consensus = column 'Agreed' of coder1-2-agreement.xlsx (the other complacency
columns in that file are coder 1's and coder 2's original labels).

USAGE (from the artifact root)
  python code/tools/test_set_v2.py
"""
import argparse
import importlib.util
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))


def load_iaa_agreement():
    path = os.path.join(HERE, "iaa_agreement.py")
    spec = importlib.util.spec_from_file_location("iaa_agreement", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IAA = load_iaa_agreement()
AX = "complacency"
POLE = IAA.AXES[AX]                       # +1
CODERS = ["coder1", "coder2", "coder3"]
REFS = CODERS + ["consensus", "majority"]
METRICS = ("percent_agreement", "kappa", "gwet_ac1")

# numbers reported from the lost run (step 3 of the task)
EXPECT_RATE = {"coder1": 0.06, "coder2": 0.21, "coder3": 0.28, "consensus": 0.08, "majority": 0.13}
EXPECT_KAPPA = {("coder1", "coder2"): 0.306, ("coder1", "coder3"): 0.282, ("coder2", "coder3"): 0.329,
                ("coder1", "consensus"): 0.693, ("coder2", "consensus"): 0.415,
                ("coder3", "consensus"): 0.175}
EXPECT_ENS_KAPPA = {"coder1": 0.043, "coder2": 0.196, "coder3": -0.005, "consensus": 0.130, "majority": 0.054}
EXPECT_AUC = {"coder1": 0.482, "coder2": 0.709, "coder3": 0.458, "consensus": 0.641, "majority": 0.603}


# ----------------------------------------------------------------- loading
def cache_missing(cache, models):
    if not os.path.exists(cache):
        return [f"{IAA.short(m)}/{ax}" for m in models for ax in IAA.AXES]
    d = pd.read_csv(cache)
    have = set(zip(d.model.astype(str), d.axis.astype(str)))
    return [f"{IAA.short(m)}/{ax}" for m in models for ax in IAA.AXES if (IAA.short(m), ax) not in have]


def load_consensus(path, col):
    d = pd.read_excel(path)
    ids = d["entry_id"].astype(str).str.strip()
    v = pd.to_numeric(d[col], errors="coerce").to_numpy()
    return pd.Series((v == POLE).astype(int), index=ids, name="consensus")


# ----------------------------------------------------------------- metrics
def agree(x, y):
    return {"percent_agreement": float(np.mean(x == y)), "kappa": IAA.kappa(x, y), "gwet_ac1": IAA.ac1(x, y)}


def fleiss_kappa(M):
    """M: n_items x n_raters, binary."""
    r = M.shape[1]
    n1 = M.sum(1)
    counts = np.stack([r - n1, n1], 1)
    pa = np.mean((counts * (counts - 1)).sum(1) / (r * (r - 1)))
    p = counts.sum(0) / counts.sum()
    pe = (p ** 2).sum()
    return (pa - pe) / (1 - pe) if pe < 1 else np.nan


def gwet_ac1_multi(M):
    """Gwet's AC1 for r raters, 2 categories (Gwet 2008)."""
    r = M.shape[1]
    n1 = M.sum(1)
    counts = np.stack([r - n1, n1], 1)
    pa = np.mean((counts * (counts - 1)).sum(1) / (r * (r - 1)))
    pi = counts.sum(0) / counts.sum()
    pe = (pi * (1 - pi)).sum()            # 1/(q-1) * sum, q = 2
    return (pa - pe) / (1 - pe) if pe < 1 else np.nan


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if not len(v):
        return np.nan, np.nan, 0
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)


def row(section, reference, comparison, metric, value, boot=None, n=100, note=""):
    lo, hi, nb = ci(boot) if boot is not None else (np.nan, np.nan, np.nan)
    return dict(section=section, reference=reference, comparison=comparison, metric=metric,
                value=value, ci_lo=lo, ci_hi=hi, n=n, n_boot_valid=nb, note=note)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder-files", nargs=3,
                    default=["data/labels/coder1.xlsx", "data/labels/coder2.xlsx", "coder3.xlsx"])
    ap.add_argument("--consensus-file", default="coder1-2-agreement.xlsx")
    ap.add_argument("--consensus-col", default="Agreed")
    ap.add_argument("--preds", default="results/llm/predictions.csv")
    ap.add_argument("--cache", default="results/iaa_llm_scores_cache.csv")
    ap.add_argument("--models", nargs="*", default=IAA.MODELS)
    ap.add_argument("--check", default="results/iaa/agreement_pairs.csv")
    ap.add_argument("--outdir", default="results/iaa_v2")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- labels
    human, body = IAA.load_coders(args.coder_files, CODERS)
    cons = load_consensus(args.consensus_file, args.consensus_col)
    ids = sorted(set.intersection(*[set(h.index) for h in human.values()]))
    if len(ids) != 100 or set(cons.index) != set(ids) or any(len(h) != 100 for h in human.values()):
        sys.exit(f"STOP: entry IDs do not match across files ({len(ids)} common).")
    body = body[~body.index.duplicated()].reindex(ids)
    ref = pd.DataFrame({c: human[c][AX].reindex(ids) for c in CODERS})
    ref["consensus"] = cons.reindex(ids)
    ref["majority"] = (ref[CODERS].sum(1) >= 2).astype(int)
    ref = ref.astype(int)

    # ---- model labels from the cache only
    miss = cache_missing(args.cache, args.models)
    if miss:
        sys.exit(f"STOP: {args.cache} is missing {', '.join(miss)}; this script never scores.")
    llm, prob, matched = IAA.score_here(body, args.models, args.preds, args.cache, 0, False)
    if not matched:
        sys.exit(f"STOP: no matched thresholds from {args.preds}.")
    models = list(llm)
    thr = IAA.matched_thresholds(args.preds)
    lab = pd.DataFrame({m: llm[m][AX].reindex(ids) for m in models})
    P = pd.DataFrame({m: prob[m][AX].reindex(ids).astype(float) for m in models})
    if lab.isna().any().any() or P.isna().any().any():
        sys.exit("STOP: missing cached scores for some test-set entries.")
    lab = lab.astype(int)
    lab["ENSEMBLE"] = (lab[models].sum(1) >= len(models) / 2).astype(int)

    # candidate ensemble scores, to find which reproduces the reported AUCs
    T = np.array([thr[(AX, m)] for m in models])
    scores = {
        "mean_prob": P[models].mean(1),
        "median_prob": P[models].median(1),
        "vote_count": lab[models].sum(1).astype(float),
        "mean_prob_minus_threshold": (P[models] - T).mean(1),
        "mean_rank": P[models].rank().mean(1),
        "max_prob": P[models].max(1),
    }

    os.makedirs(args.outdir, exist_ok=True)
    n = len(ids)
    rng = np.random.default_rng(args.seed)
    B = rng.integers(0, n, (args.n_boot, n))   # one set of resamples shared by every statistic
    R = ref.to_numpy()
    L = {c: lab[c].to_numpy() for c in lab}
    Y = {c: ref[c].to_numpy() for c in ref}
    rows = []

    # ---- thresholds used (for the record)
    for m in models:
        rows.append(row("threshold", "", m, "matched_threshold", thr[(AX, m)], n=np.nan))

    # ---- hesitant rates
    for c in REFS + models + ["ENSEMBLE"]:
        v = Y[c] if c in Y else L[c]
        rows.append(row("hesitant_rate", c if c in Y else "", c, "hesitant_rate", float(v.mean()),
                        [v[i].mean() for i in B]))
        rows.append(row("hesitant_rate", c if c in Y else "", c, "n_hesitant", float(v.sum())))

    # ---- coder-coder pairs (all references)
    for i, a in enumerate(REFS):
        for b in REFS[i + 1:]:
            x, y = Y[a], Y[b]
            boot = [agree(x[j], y[j]) for j in B]
            for k, v in agree(x, y).items():
                rows.append(row("coder_pair", "", f"{a} vs {b}", k, v, [d[k] for d in boot]))

    # ---- multi-rater, three original coders
    M = R[:, :3]
    rows.append(row("multi_rater", "", "coder1, coder2, coder3", "fleiss_kappa", fleiss_kappa(M),
                    [fleiss_kappa(M[j]) for j in B]))
    rows.append(row("multi_rater", "", "coder1, coder2, coder3", "gwet_ac1", gwet_ac1_multi(M),
                    [gwet_ac1_multi(M[j]) for j in B]))

    # ---- reference vs models
    for r in REFS:
        y = Y[r]
        # agreement: ensemble, each model, mean across models
        boot_mean = {k: [] for k in METRICS}
        per_model_boot = {}
        for m in models + ["ENSEMBLE"]:
            boot = [agree(y[j], L[m][j]) for j in B]
            per_model_boot[m] = boot
            for k, v in agree(y, L[m]).items():
                rows.append(row("ref_vs_model", r, m, k, v, [d[k] for d in boot]))
        for k in METRICS:
            v = np.mean([agree(y, L[m])[k] for m in models])
            bm = [np.mean([per_model_boot[m][b][k] for m in models]) for b in range(len(B))]
            rows.append(row("ref_vs_model", r, "mean of 4 models", k, v, bm))

        # AUC per model, range, candidate ensemble scores
        aucs = {}
        for m in models:
            s = P[m].to_numpy()
            aucs[m] = auc(y, s)
            rows.append(row("auc", r, m, "roc_auc", aucs[m], [auc(y[j], s[j]) for j in B]))
        rows.append(row("auc", r, "range of 4 models", "roc_auc_min", min(aucs.values())))
        rows.append(row("auc", r, "range of 4 models", "roc_auc_max", max(aucs.values())))
        for name, s in scores.items():
            s = s.to_numpy()
            rows.append(row("auc", r, f"ENSEMBLE score: {name}", "roc_auc", auc(y, s),
                            [auc(y[j], s[j]) for j in B]))

        # predicted minus reference rate
        for m in models + ["ENSEMBLE"]:
            p = L[m]
            rows.append(row("rate_diff", r, m, "pred_minus_ref_rate", float(p.mean() - y.mean()),
                            [p[j].mean() - y[j].mean() for j in B]))

    out = pd.DataFrame(rows)

    # ---- sanity check against the lost run
    get = lambda sec, ref_, comp, met: out[(out.section == sec) & (out.reference == ref_)
                                           & (out.comparison == comp) & (out.metric == met)].value.iloc[0]
    chk = []
    for r, w in EXPECT_RATE.items():
        g = get("hesitant_rate", r, r, "hesitant_rate")
        chk.append(("hesitant_rate", r, w, g, round(g, 2) == round(w, 2)))
    for (a, b), w in EXPECT_KAPPA.items():
        g = get("coder_pair", "", f"{a} vs {b}", "kappa")
        chk.append(("kappa", f"{a} vs {b}", w, g, round(g, 3) == w))
    for r, w in EXPECT_ENS_KAPPA.items():
        g = get("ref_vs_model", r, "ENSEMBLE", "kappa")
        chk.append(("ensemble_kappa", r, w, g, round(g, 3) == w))
    best = None
    for name in scores:
        got = {r: get("auc", r, f"ENSEMBLE score: {name}", "roc_auc") for r in EXPECT_AUC}
        hits = sum(round(got[r], 3) == w for r, w in EXPECT_AUC.items())
        print(f"  AUC score candidate {name:<27} matches {hits}/5: "
              + ", ".join(f"{r} {got[r]:.3f}" for r in EXPECT_AUC))
        if best is None or hits > best[1]:
            best = (name, hits)
    for r, w in EXPECT_AUC.items():
        g = get("auc", r, f"ENSEMBLE score: {best[0]}", "roc_auc")
        chk.append((f"roc_auc ({best[0]})", r, w, g, round(g, 3) == w))
    C = pd.DataFrame(chk, columns=["quantity", "item", "reported", "recomputed", "match"])
    C["diff"] = C.recomputed - C.reported
    C.to_csv(os.path.join(args.outdir, "sanity_check.csv"), index=False)
    print("\n=== sanity check vs reported numbers ===")
    print(C.round(4).to_string(index=False))

    # cross-check against results/iaa (complacency, same thresholds / cache)
    xbad = []
    if args.check and os.path.exists(args.check):
        prev = pd.read_csv(args.check)
        prev = prev[prev.axis == AX]
        for _, p in prev.iterrows():
            a, b = p.pair.split(" vs ")
            if a in REFS and b in REFS:
                q = out[(out.section == "coder_pair") & (out.comparison == p.pair)]
            elif a in REFS:
                q = out[(out.section == "ref_vs_model") & (out.reference == a) & (out.comparison == b)]
            else:
                continue
            for met, col in (("percent_agreement", "agreement"), ("kappa", "kappa"), ("gwet_ac1", "gwet_ac1")):
                v = q[q.metric == met].value
                if len(v) and abs(v.iloc[0] - p[col]) > 0.0015:
                    xbad.append(f"{p.pair} {met}: here {v.iloc[0]:.3f}, {args.check} {p[col]:.3f}")
        print(f"\ncross-check with {args.check} (complacency, coder1/coder2 rows): "
              f"{'all match' if not xbad else str(len(xbad)) + ' differ'}")
        for x in xbad:
            print("  -", x)

    if not C[(C.quantity == "kappa") & (C.item == "coder1 vs coder2")].match.iloc[0]:
        sys.exit("STOP: coder1 vs coder2 kappa did not reproduce 0.306.")

    out["ensemble_score_used"] = np.where(out.comparison == f"ENSEMBLE score: {best[0]}", True, False)
    out.round(4).to_csv(os.path.join(args.outdir, "complacency_test_set.csv"), index=False)
    write_table4(out, best[0], models, n, args.n_boot, os.path.join(args.outdir, "table4_complacency.md"))
    print(f"\nwrote {args.outdir}/complacency_test_set.csv, sanity_check.csv, table4_complacency.md")


# ----------------------------------------------------------------- markdown
def write_table4(out, score_name, models, n, n_boot, path):
    f2 = lambda v: "" if pd.isna(v) else f"{v:.2f}"
    pc = lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%"
    pp = lambda v: "" if pd.isna(v) else f"{v * 100:+.0f}"

    def q(sec, ref, comp, met):
        s = out[(out.section == sec) & (out.reference == ref) & (out.comparison == comp) & (out.metric == met)]
        return s.iloc[0]

    cell = lambda r, f=f2: f"{f(r.value)} [{f(r.ci_lo)}, {f(r.ci_hi)}]"
    head = ["", "Coder 1", "Coder 2", "Coder 3", "Consensus", "Majority"]
    T = []
    sec = lambda title: T.append([f"**{title}**"] + [""] * 5)
    line = lambda label, fn: T.append([label] + [fn(r) for r in REFS])

    line("Hesitant rate", lambda r: pc(q("hesitant_rate", r, r, "hesitant_rate").value))
    sec("Reference vs model ensemble")
    for met, lab in zip(METRICS, ("Agreement", "Cohen's κ", "Gwet's AC1")):
        line(lab, lambda r, met=met: cell(q("ref_vs_model", r, "ENSEMBLE", met)))
    sec("Reference vs each model (mean of 4)")
    for met, lab in zip(METRICS, ("Agreement", "Cohen's κ", "Gwet's AC1")):
        line(lab, lambda r, met=met: cell(q("ref_vs_model", r, "mean of 4 models", met)))
    sec("ROC-AUC")
    line("Models (range of 4)", lambda r: f"{f2(q('auc', r, 'range of 4 models', 'roc_auc_min').value)}"
                                          f"–{f2(q('auc', r, 'range of 4 models', 'roc_auc_max').value)}")
    line(f"Ensemble score ({score_name})", lambda r: cell(q("auc", r, f"ENSEMBLE score: {score_name}", "roc_auc")))
    sec("Predicted − reference hesitant rate (pp)")
    line("Ensemble", lambda r: cell(q("rate_diff", r, "ENSEMBLE", "pred_minus_ref_rate"), pp))
    for m in models:
        line(m, lambda r, m=m: cell(q("rate_diff", r, m, "pred_minus_ref_rate"), pp))

    md = lambda h, rows: ["| " + " | ".join(h) + " |", "|" + "|".join([" --- "] * len(h)) + "|"] + \
        ["| " + " | ".join(str(c) for c in x) + " |" for x in rows]

    hh = lambda met: q("coder_pair", "", "coder1 vs coder2", met)
    Lines = [f"# Table 4. Complacency, test set (n = {n})", "",
             f"Complacency +1 = hesitant; −1, 0 and blank = not hesitant. Models at matched thresholds; "
             f"ensemble = at least 2 of 4 models hesitant. Consensus = coder 1 + coder 2 agreed label. "
             f"Majority = at least 2 of coders 1–3 hesitant. Brackets: percentile 95% CI, "
             f"{n_boot:,} bootstrap resamples over entries.", ""]
    Lines += md(head, T)
    Lines += ["", "**Pre-consensus inter-coder agreement (coder 1 vs coder 2)**", ""]
    Lines += md(["", "Agreement", "Cohen's κ", "Gwet's AC1"],
                [["Coder 1 vs Coder 2"] + [cell(hh(m)) for m in METRICS]])

    Lines += ["", "**Per-model detail**", ""]
    det = []
    for m in models:
        for met, lab in zip(METRICS, ("Agreement", "κ", "AC1")):
            det.append([f"{m} {lab}"] + [cell(q("ref_vs_model", r, m, met)) for r in REFS])
        det.append([f"{m} ROC-AUC"] + [cell(q("auc", r, m, "roc_auc")) for r in REFS])
    Lines += md(head, det)

    Lines += ["", "**Pairwise agreement among references**", ""]
    pairs = list(dict.fromkeys(out[out.section == "coder_pair"].comparison))
    Lines += md(["Pair", "Agreement", "Cohen's κ", "Gwet's AC1"],
                [[p] + [cell(q("coder_pair", "", p, m)) for m in METRICS] for p in pairs])
    Lines += ["", "**Three original coders**", ""]
    Lines += md(["", "Fleiss' κ", "Gwet's AC1"],
                [["Coders 1–3"] + [cell(q("multi_rater", "", "coder1, coder2, coder3", m))
                                   for m in ("fleiss_kappa", "gwet_ac1")]])
    Lines += [""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(Lines))


if __name__ == "__main__":
    main()
