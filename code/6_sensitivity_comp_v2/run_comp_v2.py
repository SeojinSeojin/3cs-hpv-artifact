#!/usr/bin/env python3
"""
run_comp_v2.py - complacency sensitivity analysis with two revised prompts
(M1_comp_v2, M2_comp_v2). The main analysis is not touched: nothing here
writes outside results/sensitivity_comp_v2/.

Three stages, run in this order (each refuses to start before the previous):

  labelled   score the 203 complacency-coded labelled entries, set a matched
             threshold per model and method, report AUC [95% CI], precision,
             recall, macro-F1, threshold, facet firing rates, next to the
             existing M1_definition numbers. Writes labelled/DONE.json.
  test       (final, run once) score the 100 test entries and build the
             test_set_v2.py Table 4 for each new method. Refuses unless the
             labelled stage finished with the same prompts. Logs the prompt
             text and its sha256 (test/prompts_used.json).
  corpus     score the 7,145 model-classified entries, combine with the
             existing confidence predictions, and report period rates for
             complacency and either (crude and standardized to the Pre-COVID
             subreddit mix) and the Pre->Post change: main vs M1_comp_v2 vs
             M2_comp_v2.

Scoring is resumable: scores go to results/sensitivity_comp_v2/scores/ in
small chunks keyed by entry ID; a restart skips everything already stored.

Flags
  --mock       random probabilities instead of models, all outputs under
               results/sensitivity_comp_v2/MOCK/ and marked MOCK
  --dry-run    print the full chat messages for 3 labelled entries per method
               (+ token counts per model tokenizer if available) and exit
  --estimate   forward passes per stage and expected run time, then exit
  --score-only / --analyze-only   split a stage into its two halves

USAGE (from the artifact root, after `source env.sh`)
  python code/6_sensitivity_comp_v2/run_comp_v2.py --dry-run
  python code/6_sensitivity_comp_v2/run_comp_v2.py labelled
  python code/6_sensitivity_comp_v2/run_comp_v2.py test
  python code/6_sensitivity_comp_v2/run_comp_v2.py corpus
"""
import argparse
import json
import os
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comp_v2_core as C                                     # noqa: E402
import comp_v2_prompts as PR                                 # noqa: E402
RH = C.RH
short = C.short


def banner(mock):
    return [f"> **{C.MOCK_BANNER}**", ""] if mock else []


def md_table(df):
    cols = list(df.columns)
    L = ["| " + " | ".join(str(c) for c in cols) + " |",
         "|" + "|".join([" --- "] * len(cols)) + "|"]
    for _, r in df.iterrows():
        L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return L


f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"
pc1 = lambda v: "" if pd.isna(v) else f"{v * 100:.1f}"


# ======================================================== stage a: labelled
def stage_labelled(a):
    root = C.out_root(a.mock)
    C.ensure_mock_marker(root, a.mock)
    L = C.load_labelled()
    print(f"labelled set: {len(L)} complacency-coded entries, "
          f"{int(L.y.sum())} hesitant ({L.y.mean():.1%})")
    if not a.analyze_only:
        C.append_log(root, "labelled", "start", models=a.models, mock=a.mock)
        C.score_stage(root, "labelled", L, a.models, a.mock, a.batch_size or 8,
                      a.chunk_size, a.llm_dtype, a.load_4bit)
    if a.score_only:
        return
    miss = C.missing(root, "labelled", L, C.MODELS)
    if miss:
        sys.exit("labelled stage NOT finished; missing passes: "
                 + ", ".join(f"{short(m)}/{c}: {n}" for (m, c), n in miss.items()))

    out = os.path.join(root, "labelled")
    os.makedirs(out, exist_ok=True)
    w = C.load_scores(root, "labelled", L, C.MODELS)
    S = C.method_scores(w, C.MODELS)
    y = L.set_index("entry_id").y.reindex(w.index).to_numpy().astype(int)
    B = a.bootstrap

    rows, thr_rows, preds = [], [], {}

    def add(method, model, s, facet=None, mass=np.nan, thr=None, pred=None):
        if pred is None:
            pred = (np.asarray(s) > thr).astype(int)
        m = RH.prf(y, pred)
        auc, lo, hi, nb = C.auc_ci(y, s, B)
        r = dict(method=method, model=model, n=len(y), gold_positive_rate=float(y.mean()),
                 roc_auc=auc, roc_auc_ci_lo=lo, roc_auc_ci_hi=hi, n_boot_valid=nb,
                 matched_threshold=thr, precision=m["precision"], recall=m["recall"],
                 macro_f1=m["macro_f1"], pred_positive_rate=m["pred_positive_rate"],
                 tp=m["tp"], fp=m["fp"], fn=m["fn"], tn=m["tn"], answer_mass=mass)
        r.update(facet or {})
        rows.append(r)
        return pred

    # existing M1_definition, from results/llm/predictions.csv
    main = C.main_m1def_labelled()
    src = L.set_index("entry_id").source_row.reindex(w.index).to_numpy()
    for m in C.MODELS:
        g = main.get(short(m))
        if g is None or set(g.index) != set(src):
            sys.exit(f"STOP: M1_definition predictions for {short(m)} do not cover the same "
                     f"{len(src)} labelled entries.")
        g = g.reindex(src)
        if not (g.gold.astype(int).to_numpy() == y).all():
            sys.exit("STOP: labels in predictions.csv differ from gold_merged.csv.")
        s = g.score.astype(float).to_numpy()
        t = C.matched_threshold(y, s)
        thr_rows.append(dict(method="M1_definition", model=short(m), threshold=t))
        preds[("M1_definition", short(m))] = add("M1_definition", short(m), s, thr=t)
        preds[("M1_definition", "_score_" + short(m))] = s

    for meth, spec in PR.METHODS.items():
        for m in C.MODELS:
            s = S[(short(m), meth)].to_numpy()
            t = C.matched_threshold(y, s)
            thr_rows.append(dict(method=meth, model=short(m), threshold=t))
            facet = {}
            for cid in spec["conditions"]:
                p = w[f"p__{short(m)}__{cid}"].to_numpy()
                facet[f"fire_rate_{cid}"] = float((p > 0.5).mean())   # LLMScorer: fires = P(Yes) > 0.5
            if meth == "M2_comp_v2":
                facet["fire_rate_A_and_not_B"] = float(
                    ((w[f"p__{short(m)}__M2V2.A"] > 0.5) & ~(w[f"p__{short(m)}__M2V2.B"] > 0.5)).mean())
            mass = float(np.nanmean([w[f"mass__{short(m)}__{c}"].mean() for c in spec["conditions"]]))
            preds[(meth, short(m))] = add(meth, short(m), s, facet, mass, thr=t)
            preds[(meth, "_score_" + short(m))] = s

    # ENSEMBLE: at least 2 of 4 (votes >= n/2); AUC on the mean score, as Table 4
    for meth in ["M1_definition"] + PR.METHOD_NAMES:
        votes = sum(preds[(meth, short(m))] for m in C.MODELS)
        pred = (votes >= len(C.MODELS) / 2).astype(int)
        s = np.mean([preds[(meth, "_score_" + short(m))] for m in C.MODELS], axis=0)
        add(meth, "ENSEMBLE", s, thr=np.nan, pred=pred)

    R = pd.DataFrame(rows)
    R.insert(0, "mock", a.mock)
    R.to_csv(os.path.join(out, "labelled_metrics.csv"), index=False)
    T = pd.DataFrame(thr_rows)
    T.insert(0, "mock", a.mock)
    T.to_csv(os.path.join(out, "thresholds.csv"), index=False)
    sc = w.copy()
    for (m, meth), s in S.items():
        sc[f"score__{m}__{meth}"] = s
    sc.insert(0, "y", y)
    sc.insert(0, "mock", a.mock)
    sc.reset_index().to_csv(os.path.join(out, "labelled_scores.csv"), index=False)

    order = {"M1_definition": 0, "M1_comp_v2": 1, "M2_comp_v2": 2}
    mo = {short(m): i for i, m in enumerate(C.MODELS)}
    mo["ENSEMBLE"] = 99
    R = R.assign(_m=R.model.map(mo), _k=R.method.map(order)).sort_values(["_m", "_k"])
    tab = pd.DataFrame({
        "Model": R.model, "Method": R.method,
        "ROC-AUC [95% CI]": [f"{f3(x)} [{f3(l)}, {f3(h)}]" for x, l, h in
                             zip(R.roc_auc, R.roc_auc_ci_lo, R.roc_auc_ci_hi)],
        "Precision": R.precision.map(f3), "Recall": R.recall.map(f3),
        "Macro-F1": R.macro_f1.map(f3), "Matched threshold": R.matched_threshold.map(f3),
        "Pred. rate": R.pred_positive_rate.map(f3),
        "Fire A": R.get("fire_rate_M2V2.A", pd.Series(np.nan, index=R.index)).map(f3),
        "Fire B": R.get("fire_rate_M2V2.B", pd.Series(np.nan, index=R.index)).map(f3),
        "A and not B": R.get("fire_rate_A_and_not_B", pd.Series(np.nan, index=R.index)).map(f3),
    })
    Lm = [f"# Complacency, labelled set (n = {len(y)}, hesitant {y.mean():.1%})", ""] + banner(a.mock) + [
        "Development check. M1_definition = main analysis (scores from results/llm/predictions.csv). "
        "Matched threshold = quantile of the model's score at 1 - annotator hesitant rate "
        "(apply_matched_threshold.py); prediction = score > threshold. "
        f"ROC-AUC CI: percentile bootstrap, {B} resamples over entries, seed {C.SEED}. "
        "ENSEMBLE = at least 2 of 4 models; its AUC uses the mean of the 4 scores and it has no threshold. "
        "M2_comp_v2 score = min(P(A=Yes), 1 - P(B=Yes)). Fire A / Fire B = share of entries with "
        "P(Yes) > 0.5 for that facet; A and not B = share with A firing and B not.", "",
        f"Prompt sha256: `{PR.prompt_sha256()}`", ""] + md_table(tab) + [""]
    with open(os.path.join(out, "labelled_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(Lm))
    print("\n".join(Lm))
    C.write_json(C.done_path(root, "labelled"), dict(
        stage="labelled", finished=time.strftime("%Y-%m-%d %H:%M:%S"), mock=a.mock,
        prompt_sha256=PR.prompt_sha256(), n=len(y), models=C.MODELS,
        thresholds=T.drop(columns="mock").to_dict("records")))
    C.append_log(root, "labelled", "done", mock=a.mock)
    print(f"\nwrote {out}/labelled_table.md, labelled_metrics.csv, thresholds.csv, "
          f"labelled_scores.csv, DONE.json")


def read_thresholds(root):
    T = pd.read_csv(os.path.join(root, "labelled", "thresholds.csv"))
    return {(r.method, r.model): float(r.threshold) for r in T.itertuples()}


# ============================================================ stage b: test
def build_table4(TS, ids, ref, P, thr, n_boot, seed):
    """test_set_v2.main() rows for one method; ensemble AUC score = mean_prob
    (the score used in the main Table 4)."""
    models = list(P.columns)
    lab = pd.DataFrame({m: (P[m] > thr[m]).astype(int) for m in models})   # iaa: p > t
    lab["ENSEMBLE"] = (lab[models].sum(1) >= len(models) / 2).astype(int)
    scores = {"mean_prob": P[models].mean(1)}
    n = len(ids)
    rng = np.random.default_rng(seed)
    B = rng.integers(0, n, (n_boot, n))
    R_ = ref.to_numpy()
    Lb = {c: lab[c].to_numpy() for c in lab}
    Y = {c: ref[c].to_numpy() for c in ref}
    row, agree, auc = TS.row, TS.agree, TS.auc
    rows = []
    for m in models:
        rows.append(row("threshold", "", m, "matched_threshold", thr[m], n=np.nan))
    for c in TS.REFS + models + ["ENSEMBLE"]:
        v = Y[c] if c in Y else Lb[c]
        rows.append(row("hesitant_rate", c if c in Y else "", c, "hesitant_rate", float(v.mean()),
                        [v[i].mean() for i in B]))
        rows.append(row("hesitant_rate", c if c in Y else "", c, "n_hesitant", float(v.sum())))
    for i, x_ in enumerate(TS.REFS):
        for y_ in TS.REFS[i + 1:]:
            x, y = Y[x_], Y[y_]
            boot = [agree(x[j], y[j]) for j in B]
            for k, v in agree(x, y).items():
                rows.append(row("coder_pair", "", f"{x_} vs {y_}", k, v, [d[k] for d in boot]))
    M = R_[:, :3]
    rows.append(row("multi_rater", "", "coder1, coder2, coder3", "fleiss_kappa", TS.fleiss_kappa(M),
                    [TS.fleiss_kappa(M[j]) for j in B]))
    rows.append(row("multi_rater", "", "coder1, coder2, coder3", "gwet_ac1", TS.gwet_ac1_multi(M),
                    [TS.gwet_ac1_multi(M[j]) for j in B]))
    for r in TS.REFS:
        y = Y[r]
        per_model_boot = {}
        for m in models + ["ENSEMBLE"]:
            boot = [agree(y[j], Lb[m][j]) for j in B]
            per_model_boot[m] = boot
            for k, v in agree(y, Lb[m]).items():
                rows.append(row("ref_vs_model", r, m, k, v, [d[k] for d in boot]))
        for k in TS.METRICS:
            v = np.mean([agree(y, Lb[m])[k] for m in models])
            bm = [np.mean([per_model_boot[m][b][k] for m in models]) for b in range(len(B))]
            rows.append(row("ref_vs_model", r, "mean of 4 models", k, v, bm))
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
        for m in models + ["ENSEMBLE"]:
            p = Lb[m]
            rows.append(row("rate_diff", r, m, "pred_minus_ref_rate", float(p.mean() - y.mean()),
                            [p[j].mean() - y[j].mean() for j in B]))
    out = pd.DataFrame(rows)
    out["ensemble_score_used"] = out.comparison == "ENSEMBLE score: mean_prob"
    return out, models


def write_t4(TS, out, models, n, n_boot, path, method, mock, extra=()):
    TS.write_table4(out, "mean_prob", models, n, n_boot, path)
    txt = open(path, encoding="utf-8").read()
    head = f"# Table 4. Complacency, test set (n = {n})"
    new = [f"# Table 4. Complacency, test set (n = {n}) - {method}", ""] + banner(mock) + list(extra)
    txt = txt.replace(head, "\n".join(new).rstrip(), 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def stage_test(a):
    root = C.out_root(a.mock)
    C.ensure_mock_marker(root, a.mock)
    lab_done = C.require_done(root, "labelled", "the test-set stage")
    out = os.path.join(root, "test")
    os.makedirs(out, exist_ok=True)
    sha = PR.prompt_sha256()

    pu = os.path.join(out, "prompts_used.json")
    if os.path.exists(pu):
        prev = json.load(open(pu))
        if prev.get("prompt_sha256") != sha:
            sys.exit(f"REFUSED: the test set was already scored with prompt hash "
                     f"{prev.get('prompt_sha256')}; the current prompts hash to {sha}. "
                     f"The test set is run once; it will not be re-scored with different prompts.")
        print(f"test stage already started with these prompts (sha256 {sha[:12]}...); "
              f"resuming / rebuilding tables from stored scores")
    else:
        C.write_json(pu, dict(prompt_sha256=sha, first_started=time.strftime("%Y-%m-%d %H:%M:%S"),
                              mock=a.mock, labelled_done=lab_done, prompts=PR.prompt_record()))
    if os.path.exists(C.done_path(root, "test")):
        print("NOTE: test stage already finished; the stored scores are reused, nothing is re-scored.")

    TS, ids, E, ref = C.load_test()
    if not a.analyze_only:
        C.append_log(root, "test", "start", models=a.models, mock=a.mock)
        C.score_stage(root, "test", E, a.models, a.mock, a.batch_size or 8,
                      a.chunk_size, a.llm_dtype, a.load_4bit)
    if a.score_only:
        return
    miss = C.missing(root, "test", E, C.MODELS)
    if miss:
        sys.exit("test stage NOT finished; missing passes: "
                 + ", ".join(f"{short(m)}/{c}: {n}" for (m, c), n in miss.items()))

    thr = read_thresholds(root)
    w = C.load_scores(root, "test", E, C.MODELS).reindex(ids)
    S = C.method_scores(w, C.MODELS)
    n, nb, sd = len(ids), a.n_boot_test, a.seed_test
    sha_line = [f"Prompt sha256: `{sha}` (full text in test/prompts_used.json). "
                f"Thresholds: matched, from the labelled stage.", ""]
    tables = {}
    for meth in PR.METHOD_NAMES:
        P = pd.DataFrame({short(m): S[(short(m), meth)].reindex(ids).to_numpy() for m in C.MODELS},
                         index=ids)
        t4, models = build_table4(TS, ids, ref, P, {short(m): thr[(meth, short(m))] for m in C.MODELS},
                                  nb, sd)
        t4.insert(0, "method", meth)
        t4.insert(0, "mock", a.mock)
        t4.round(4).to_csv(os.path.join(out, f"complacency_test_set_{meth}.csv"), index=False)
        write_t4(TS, t4, models, n, nb, os.path.join(out, f"table4_{meth}.md"), meth, a.mock, sha_line)
        tables[meth] = t4
        pd.concat([P.add_prefix("score__"), w], axis=1).rename_axis("entry_id").reset_index() \
            .to_csv(os.path.join(out, f"test_scores_{meth}.csv"), index=False)

    # main M1_definition, rebuilt from the stored test-set scores with the same code
    note = []
    if os.path.exists(C.TEST_CACHE_MAIN):
        cache = pd.read_csv(C.TEST_CACHE_MAIN, dtype={"entry_id": str})
        cache = cache[cache.axis == C.AXIS]
        P = pd.DataFrame({short(m): cache[cache.model == short(m)].set_index("entry_id").p.reindex(ids)
                          for m in C.MODELS}, index=ids).astype(float)
        if not P.isna().any().any():
            main = C.main_m1def_labelled()
            thr_main = {short(m): C.matched_threshold(main[short(m)].gold, main[short(m)].score)
                        for m in C.MODELS}
            t4, models = build_table4(TS, ids, ref, P, thr_main, nb, sd)
            t4.insert(0, "method", "M1_definition")
            t4.insert(0, "mock", False)
            t4.round(4).to_csv(os.path.join(out, "complacency_test_set_M1_definition.csv"), index=False)
            write_t4(TS, t4, models, n, nb, os.path.join(out, "table4_M1_definition.md"),
                     "M1_definition (main analysis, rebuilt from results/iaa_llm_scores_cache.csv)", False)
            tables["M1_definition"] = t4
            if os.path.exists(C.TEST_MAIN_OUT):
                prev = pd.read_csv(C.TEST_MAIN_OUT)
                k = ["section", "reference", "comparison", "metric"]
                j = t4.round(4).merge(prev, on=k, suffixes=("", "_main"))
                d = (j.value - j.value_main).abs().max()
                note.append(f"M1_definition rebuild vs {os.path.relpath(C.TEST_MAIN_OUT, C.ROOT)}: "
                            f"{len(j)} shared cells, max |diff| = {d:.4g}")
                print("  " + note[-1])

    # side by side
    keys = [("hesitant_rate", None, "ENSEMBLE", "hesitant_rate", "Ensemble hesitant rate"),
            ("ref_vs_model", "ref", "ENSEMBLE", "percent_agreement", "Ensemble agreement"),
            ("ref_vs_model", "ref", "ENSEMBLE", "kappa", "Ensemble Cohen's κ"),
            ("ref_vs_model", "ref", "ENSEMBLE", "gwet_ac1", "Ensemble Gwet's AC1"),
            ("auc", "ref", "ENSEMBLE score: mean_prob", "roc_auc", "Ensemble ROC-AUC (mean_prob)"),
            ("rate_diff", "ref", "ENSEMBLE", "pred_minus_ref_rate", "Ensemble pred − ref rate")]
    sbs = []
    for meth in ["M1_definition"] + PR.METHOD_NAMES:
        if meth not in tables:
            continue
        t = tables[meth]
        for sec, rr, comp, met, lab in keys:
            for r in (TS.REFS if rr else [""]):
                q = t[(t.section == sec) & (t.reference == r) & (t.comparison == comp) & (t.metric == met)]
                if len(q):
                    q = q.iloc[0]
                    sbs.append(dict(quantity=lab, reference=r or "-", method=meth, value=q.value,
                                    ci_lo=q.ci_lo, ci_hi=q.ci_hi))
    sbs = pd.DataFrame(sbs)
    sbs.insert(0, "mock", a.mock)
    sbs.to_csv(os.path.join(out, "test_side_by_side.csv"), index=False)
    sbs["cell"] = [f"{f3(v)} [{f3(l)}, {f3(h)}]" if pd.notna(l) else f3(v)
                   for v, l, h in zip(sbs.value, sbs.ci_lo, sbs.ci_hi)]
    wide = sbs.pivot_table(index=["quantity", "reference"], columns="method", values="cell",
                           aggfunc="first").reset_index()
    wide = wide[["quantity", "reference"] + [m for m in ["M1_definition"] + PR.METHOD_NAMES
                                              if m in wide.columns]]
    Lm = [f"# Complacency, test set (n = {n}): main vs revised prompts", ""] + banner(a.mock) + sha_line + [
        "Ensemble = at least 2 of 4 models at matched thresholds. Brackets: percentile 95% CI, "
        f"{nb:,} bootstrap resamples over entries (seed {sd}). Full layout per method in table4_<method>.md.",
        ""] + md_table(wide) + [""] + [f"- {x}" for x in note] + [""]
    with open(os.path.join(out, "test_side_by_side.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(Lm))
    print("\n".join(Lm))
    C.write_json(C.done_path(root, "test"), dict(
        stage="test", finished=time.strftime("%Y-%m-%d %H:%M:%S"), mock=a.mock,
        prompt_sha256=sha, n=n, models=C.MODELS, n_boot=nb, seed=sd))
    C.append_log(root, "test", "done", mock=a.mock)
    print(f"\nwrote {out}/table4_<method>.md, complacency_test_set_<method>.csv, "
          f"test_side_by_side.md, prompts_used.json, DONE.json")


# ========================================================== stage c: corpus
def mix_check(rates):
    """Compare the rebuilt main ENSEMBLE 'hesitant' rates with analysis_mix.py's
    output in results/analysis_ensemble/mix.txt, when that file exists."""
    p = os.path.join(C.ROOT, "results/analysis_ensemble/mix.txt")
    if not os.path.exists(p):
        return None
    txt = open(p, encoding="utf-8").read()
    if "outcome = hesitant" not in txt:
        return None
    got = {}
    crude = re.search(r"crude rate by period\n((?:  \S+\s+[\d.]+%.*\n)+)", txt)
    std = re.search(r"standardized to the PRE_COVID subreddit mix\n((?:  \S+\s+[\d.]+%.*\n)+)", txt)
    for kind, mm in (("crude", crude), ("standardized", std)):
        if mm:
            for line in mm.group(1).splitlines():
                per, val = line.split()[:2]
                got[(kind, per)] = float(val.rstrip("%"))
    r = rates[(rates.method == "M1_definition") & (rates.model == "ENSEMBLE") & (rates.outcome == "either")]
    diffs = []
    for _, x in r.iterrows():
        k = (x.measure, x.period)
        if k in got:
            diffs.append(abs(round(x.rate * 100, 1) - got[k]))
    return (len(diffs), max(diffs) if diffs else float("nan"))


def stage_corpus(a):
    root = C.out_root(a.mock)
    C.ensure_mock_marker(root, a.mock)
    C.require_done(root, "labelled", "the corpus stage")
    C.require_done(root, "test", "the corpus stage")
    E = C.load_corpus_entries()
    print(f"corpus: {len(E)} model-classified entries")
    if not a.analyze_only:
        C.append_log(root, "corpus", "start", models=a.models, mock=a.mock)
        C.score_stage(root, "corpus", E, a.models, a.mock, a.batch_size or 4,
                      a.chunk_size, a.llm_dtype, a.load_4bit)
    if a.score_only:
        return
    miss = C.missing(root, "corpus", E, C.MODELS)
    if miss:
        sys.exit("corpus stage NOT finished; missing passes: "
                 + ", ".join(f"{short(m)}/{c}: {n}" for (m, c), n in miss.items()))

    out = os.path.join(root, "corpus")
    os.makedirs(out, exist_ok=True)
    AM = C.load_by_path("analysis_mix", "code/5_analysis/analysis_mix.py")
    thr = read_thresholds(root)
    w = C.load_scores(root, "corpus", E, C.MODELS)
    S = C.method_scores(w, C.MODELS)

    e = pd.read_csv(C.ENTRIES, low_memory=False)
    e["item_id"] = e.item_id.astype(str)
    is_h = e.label_source == "human"
    frames = {"M1_definition": e}
    for meth in PR.METHOD_NAMES:
        f = e.copy()
        for m in C.MODELS:
            sel = (~is_h) & (f.model == short(m))
            s = S[(short(m), meth)].reindex(f.loc[sel, "item_id"]).to_numpy()
            if np.isnan(s).any():
                sys.exit(f"STOP: {int(np.isnan(s).sum())} corpus entries lack a {meth} score for {short(m)}")
            f.loc[sel, "p_complacency"] = s
            f.loc[sel, "pred_complacency"] = (s > thr[(meth, short(m))]).astype(int)
        # ENSEMBLE (apply_matched_threshold.py): votes >= n_models / 2, p = mean;
        # gold posts keep their human labels; confidence is left as it is
        mod = f[(~is_h) & (f.model != "ENSEMBLE")]
        votes = mod.groupby("item_id").pred_complacency.sum()
        pmean = mod.groupby("item_id").p_complacency.mean()
        nmod = mod.model.nunique()
        sel = (~is_h) & (f.model == "ENSEMBLE")
        f.loc[sel, "pred_complacency"] = (votes.reindex(f.loc[sel, "item_id"]) >= nmod / 2).astype(int).to_numpy()
        f.loc[sel, "p_complacency"] = pmean.reindex(f.loc[sel, "item_id"]).to_numpy()
        f["hesitant"] = f[["pred_confidence", "pred_complacency"]].max(axis=1)
        if a.mock:
            f.insert(0, "mock", True)
        f.to_csv(os.path.join(out, f"entries_{meth}.csv"), index=False)
        frames[meth] = f

    rows = []
    models = [short(m) for m in C.MODELS] + ["ENSEMBLE"]
    for meth, f in frames.items():
        for m in models:
            d = f[f.model == m]
            pre = d[d.period == "PRE_COVID"]
            wts = pre.subreddit.value_counts(normalize=True)
            for oc, col in (("complacency", "pred_complacency"), ("either", "hesitant")):
                st = AM.standardize(d, col, wts) if len(pre) else {}
                for per in C.PERIODS:
                    g = d[d.period == per]
                    if not len(g):
                        continue
                    k, n = int(g[col].sum()), len(g)
                    lo, hi = AM.wilson(k, n)
                    rows.append(dict(method=meth, model=m, outcome=oc, measure="crude", period=per,
                                     n=n, k=k, rate=k / n, ci_lo=lo, ci_hi=hi, coverage=1.0))
                    if per in st:
                        rows.append(dict(method=meth, model=m, outcome=oc, measure="standardized",
                                         period=per, n=n, k=np.nan, rate=st[per]["rate"],
                                         ci_lo=np.nan, ci_hi=np.nan, coverage=st[per]["coverage"]))
    R = pd.DataFrame(rows)
    ch = (R[R.period == "POST_COVID"].set_index(["method", "model", "outcome", "measure"]).rate
          - R[R.period == "PRE_COVID"].set_index(["method", "model", "outcome", "measure"]).rate)
    ch = ch.rename("pre_to_post_change").reset_index()
    R.insert(0, "mock", a.mock)
    R.to_csv(os.path.join(out, "corpus_period_rates.csv"), index=False)
    ch.insert(0, "mock", a.mock)
    ch.to_csv(os.path.join(out, "corpus_pre_post_change.csv"), index=False)
    T = pd.read_csv(os.path.join(root, "labelled", "thresholds.csv"))
    T.to_csv(os.path.join(out, "thresholds_used.csv"), index=False)

    chk = mix_check(R)
    Lm = [f"# Complacency sensitivity: corpus period rates (main vs revised prompts)", ""] + banner(a.mock) + [
        f"{len(E):,} model-classified entries per model; the 542 gold entries keep their human labels "
        "(as in the main analysis). Either = confidence or complacency; confidence predictions are the "
        "main analysis's (results/entries_matched.csv) in every column. Models at matched thresholds "
        "from the labelled set; ENSEMBLE = at least 2 of 4. Standardized = each period's subreddit "
        "rates reweighted to the Pre-COVID subreddit mix of the same model (analysis_mix.standardize). "
        "Rates in %, change = Post − Pre in percentage points.", "",
        f"Prompt sha256: `{PR.prompt_sha256()}`", ""]
    if chk:
        Lm += [f"Check: main ENSEMBLE either-rates rebuilt here vs results/analysis_ensemble/mix.txt: "
               f"{chk[0]} values, max |diff| = {chk[1]:.1f} pp", ""]
    order = {"M1_definition": 0, "M1_comp_v2": 1, "M2_comp_v2": 2}
    for oc, title in (("complacency", "Complacency"), ("either", "Either (confidence or complacency)")):
        tab = []
        for m in models:
            for meth in sorted(frames, key=order.get):
                r = R[(R.method == meth) & (R.model == m) & (R.outcome == oc)]
                rec = {"Model": m, "Method": ("main (M1_definition)" if meth == "M1_definition" else meth)}
                for meas, lab in (("crude", "Crude"), ("standardized", "Std")):
                    for per, pl in zip(C.PERIODS, ("Pre", "COVID", "Post")):
                        v = r[(r.measure == meas) & (r.period == per)].rate
                        rec[f"{lab} {pl}"] = pc1(v.iloc[0]) if len(v) else ""
                    c_ = ch[(ch.method == meth) & (ch.model == m) & (ch.outcome == oc) & (ch.measure == meas)]
                    rec[f"{lab} Δ"] = (f"{c_.pre_to_post_change.iloc[0] * 100:+.1f}" if len(c_) else "")
                tab.append(rec)
        Lm += [f"## {title}", ""] + md_table(pd.DataFrame(tab)) + [""]
    with open(os.path.join(out, "corpus_side_by_side.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(Lm))
    print("\n".join(Lm))
    C.write_json(C.done_path(root, "corpus"), dict(
        stage="corpus", finished=time.strftime("%Y-%m-%d %H:%M:%S"), mock=a.mock,
        prompt_sha256=PR.prompt_sha256(), n_entries=len(E), models=C.MODELS))
    C.append_log(root, "corpus", "done", mock=a.mock)
    print(f"\nwrote {out}/corpus_side_by_side.md, corpus_period_rates.csv, "
          f"corpus_pre_post_change.csv, entries_<method>.csv, DONE.json")


# ================================================================ dry run
def load_tok(model_id, how):
    if how == "none":
        return None, "not requested"
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=(how == "local"))
        return tok, "ok"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e).splitlines()[0][:110]}"


def dry_run(a):
    from models import spec, infer_think
    root = os.path.join(C.out_root(a.mock), "dry_run")
    os.makedirs(root, exist_ok=True)
    L = C.load_labelled(verbose=False).head(a.n_dry)
    lines = [f"DRY RUN - prompt sha256 {PR.prompt_sha256()}",
             f"{len(L)} labelled entries (first {a.n_dry} in run_hesitancy.prepare order); "
             f"text cut at {C.MAX_CHARS} characters", ""]
    msgs_all = []
    for meth, sp in PR.METHODS.items():
        lines += ["=" * 78, f"{meth}   ({sp['rule']})", "=" * 78]
        for _, r in L.iterrows():
            for cid in sp["conditions"]:
                msgs = [{"role": "system", "content": RH.LLM_SYSTEM},
                        {"role": "user", "content": RH.LLM_USER.format(post=r.text,
                                                                       question=PR.CONDITIONS[cid])}]
                msgs_all.append((meth, r.entry_id, cid, r.text, msgs))
                lines += [f"--- entry {r.entry_id} (gold complacency hesitant = {int(r.y)})  "
                          f"condition {cid} ---"]
                for mm in msgs:
                    lines += [f"[{mm['role']}]", mm["content"], ""]
    # token counts per model tokenizer, with the chat template exactly as
    # LLMScorer._prompt builds it (and tokenised as LLMScorer.score does)
    tc, status, templ = [], {}, []
    for m in C.MODELS:
        tok, st = load_tok(m, a.tokenizers)
        status[m] = st
        if tok is None:
            continue
        s = spec(m)
        think = s["think"] if s["think"] != "auto" else infer_think(m)
        fake = SimpleNamespace(tok=tok, think=think, HARMONY_FINAL=RH.LLMScorer.HARMONY_FINAL)
        for meth, eid, cid, text, _ in msgs_all:
            try:
                prompt = RH.LLMScorer._prompt(fake, text, PR.CONDITIONS[cid])
                n = len(tok(prompt)["input_ids"])
                ref = RH.LLMScorer._prompt(fake, text, RH.conditions("M1_definition", "llm", C.AXIS)[0]["text"])
                nref = len(tok(ref)["input_ids"])
                tc.append(dict(model=short(m), method=meth, entry_id=eid, condition=cid,
                               n_tokens=n, n_tokens_M1_definition=nref))
                if eid == L.entry_id.iloc[0] and cid in ("M1V2.COMP",):
                    templ += ["=" * 78, f"chat template applied, {short(m)} (think={think}), "
                                        f"entry {eid}, {cid}", "=" * 78, prompt, ""]
            except Exception as e:
                status[m] = f"template failed: {type(e).__name__}: {str(e)[:100]}"
                break
    lines += ["=" * 78, "TOKEN COUNTS (prompt length per forward pass)", "=" * 78]
    for m, st in status.items():
        lines.append(f"  {short(m):<22} tokenizer: {st}")
    if tc:
        T = pd.DataFrame(tc)
        T.to_csv(os.path.join(root, "token_counts.csv"), index=False)
        lines += ["", T.to_string(index=False)]
    else:
        lines += ["  no tokenizer available; token counts skipped "
                  "(use --tokenizers download to fetch them from the Hub)"]
    lines += [""] + templ
    txt = "\n".join(lines)
    with open(os.path.join(root, "dry_run_prompts.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print(f"\nwrote {root}/dry_run_prompts.txt" + (" and token_counts.csv" if tc else ""))


# =============================================================== estimate
def estimate(a):
    """Forward passes per stage, and run time scaled from the main corpus run
    (results/corpus/report_<model>.md: wall clock for 2 x N passes)."""
    root = C.out_root(a.mock)
    os.makedirs(root, exist_ok=True)
    k = len(PR.CONDITIONS)
    sets = {"labelled": C.load_labelled(verbose=False)}
    try:
        sets["test"] = C.load_test()[2]
    except SystemExit as e:
        print(f"  test set not loadable here: {e}")
    sets["corpus"] = C.load_corpus_entries()
    over = len(RH.LLM_SYSTEM) + len(RH.LLM_USER.format(post="", question=""))
    q_main = np.mean([len(RH.conditions("M1_definition", "llm", ax)[0]["text"])
                      for ax in ("confidence", "complacency")])
    base_chars = over + q_main + sets["corpus"].text.str.len().mean()
    timing = {}
    for m in C.MODELS:
        p = os.path.join(C.ROOT, "results/corpus", f"report_{short(m)}.md")
        if os.path.exists(p):
            t = open(p, encoding="utf-8").read()
            wc = re.search(r"wall clock: ([\d.]+) min", t)
            calls = re.search(r"= (\d+) calls", t)
            if wc and calls:
                timing[short(m)] = float(wc.group(1)) * 60 / int(calls.group(1))
    lines = ["# Forward passes and expected run time", "",
             f"Passes = entries x {k} conditions (M1_comp_v2: 1, M2_comp_v2: 2) x 4 models. "
             "One pass = one prompt; nothing is generated.", ""]
    rows = []
    for st, E in sets.items():
        n = len(E)
        mean_c = E.text.str.len().mean()
        rec = {"Stage": st, "Entries": n, "Passes / model": n * k, "Passes total": n * k * len(C.MODELS),
               "Mean post chars": f"{mean_c:.0f}"}
        tot = 0.0
        for m in C.MODELS:
            if short(m) not in timing:
                rec[short(m)] = "n/a"
                continue
            sec = sum(timing[short(m)] * (over + len(q) + mean_c) / base_chars * n
                      for q in PR.CONDITIONS.values())
            rec[f"{short(m)} (min)"] = f"{sec / 60:.1f}"
            tot += sec
        rec["Total scoring (min)"] = f"{tot / 60:.1f}" if timing else "n/a"
        rows.append(rec)
    lines += md_table(pd.DataFrame(rows)) + [""]
    if timing:
        lines += ["Timing basis: main corpus run (results/corpus/report_<model>.md), seconds per pass = "
                  + ", ".join(f"{m} {v * 1000:.1f} ms" for m, v in timing.items())
                  + ". That run used batch size 4 on one GPU; the GPU type is not recorded in the repo. "
                  "Scaled by prompt length in characters (system + wrapper + question + post) relative "
                  "to the main run's average prompt. Excludes model download and load time, "
                  "which recur every session on a wiped server (~49 GB of weights for the four models).", ""]
    txt = "\n".join(lines)
    with open(os.path.join(root, "estimate.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


# ================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", nargs="?", choices=["labelled", "test", "corpus"])
    ap.add_argument("--mock", action="store_true", help="random probabilities; outputs under MOCK/")
    ap.add_argument("--dry-run", action="store_true", help="print prompts for 3 labelled entries and exit")
    ap.add_argument("--n-dry", type=int, default=3)
    ap.add_argument("--tokenizers", choices=["local", "download", "none"], default="local",
                    help="dry run: tokenizers from the local HF cache only (default), "
                         "allow download, or skip")
    ap.add_argument("--estimate", action="store_true", help="passes and run-time estimate, then exit")
    ap.add_argument("--models", nargs="+", default=C.MODELS,
                    help="score only these models (analysis always needs all four)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default 8 for labelled/test (as step 3), 4 for corpus (as step 4)")
    ap.add_argument("--chunk-size", type=int, default=128,
                    help="passes per stored chunk; a crash loses at most one chunk")
    ap.add_argument("--llm-dtype", default="bfloat16")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000, help="labelled-set AUC CI resamples")
    ap.add_argument("--n-boot-test", type=int, default=1000, help="as test_set_v2.py")
    ap.add_argument("--seed-test", type=int, default=0, help="as test_set_v2.py")
    a = ap.parse_args()
    unknown = [m for m in a.models if m not in C.MODELS]
    if unknown:
        sys.exit(f"unknown model(s) {unknown}; choose from {C.MODELS}")
    if a.dry_run:
        return dry_run(a)
    if a.estimate:
        return estimate(a)
    if not a.stage:
        ap.error("give a stage (labelled, test, corpus), --dry-run or --estimate")
    if a.mock:
        print(f"*** {C.MOCK_BANNER}\n*** outputs under {C.OUT_MOCK}\n")
    {"labelled": stage_labelled, "test": stage_test, "corpus": stage_corpus}[a.stage](a)


if __name__ == "__main__":
    main()
