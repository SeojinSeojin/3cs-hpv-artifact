#!/usr/bin/env python3
"""
comp_v2_core.py - shared pieces for the complacency sensitivity analysis.

Everything that already exists in the main pipeline is imported, not copied:
    run_hesitancy      prepare, axis_gold, LLMScorer, prf, MAX_CHARS
    run_full_corpus    load_sheet, attach_gold
    test_set_v2        coder loading, agreement metrics, write_table4
    analysis_mix       standardize (direct standardization to the Pre mix)
    models             DEFAULT_SWEEP (the four models of run_all.sh)

New here: a resumable score store (small CSV chunks keyed by entry ID), a
mock scorer for CPU runs, and the glue that turns stored scores into tables.
"""
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for sub in ("common", "4_scoring", "5_analysis", "tools"):
    p = os.path.join(ROOT, "code", sub)
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, HERE)

import run_hesitancy as RH                                   # noqa: E402
from models import DEFAULT_SWEEP                             # noqa: E402
from csv_io import read_csv_any                              # noqa: E402
import comp_v2_prompts as PR                                 # noqa: E402

AXIS = "complacency"
POLE = RH.HESITANCY_POLE[AXIS]          # +1
MODELS = list(DEFAULT_SWEEP)            # same four as run_all.sh
MAX_CHARS = RH.MAX_CHARS                # 3000
SEED = RH.SEED                          # 42
PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]
short = lambda m: str(m).split("/")[-1]

OUT_REAL = os.path.join(ROOT, "results", "sensitivity_comp_v2")
OUT_MOCK = os.path.join(OUT_REAL, "MOCK")
MOCK_BANNER = ("MOCK RUN - random probabilities, NOT model output. Structure check only: "
               "no M1_comp_v2 / M2_comp_v2 number in this file means anything (rows for the "
               "main analysis, M1_definition, are the real existing numbers).")

# inputs (paths as in run_all.sh / test_set_v2.py)
GOLD = os.path.join(ROOT, "data/labels/gold_merged.csv")
FINAL = os.path.join(ROOT, "data/derived/hpv_all_final.csv")
PREDS = os.path.join(ROOT, "results/llm/predictions.csv")
ENTRIES = os.path.join(ROOT, "results/entries_matched.csv")
TEST_CACHE_MAIN = os.path.join(ROOT, "results/iaa_llm_scores_cache.csv")
TEST_MAIN_OUT = os.path.join(ROOT, "results/iaa_v2/complacency_test_set.csv")
CODER_FILES = [os.path.join(ROOT, p) for p in
               ("data/labels/coder1.xlsx", "data/labels/coder2.xlsx", "coder3.xlsx")]
CONSENSUS_FILE = os.path.join(ROOT, "coder1-2-agreement.xlsx")
CONSENSUS_COL = "Agreed"


def load_by_path(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def out_root(mock):
    return OUT_MOCK if mock else OUT_REAL


def ensure_mock_marker(root, mock):
    os.makedirs(root, exist_ok=True)
    if mock:
        with open(os.path.join(root, "README_MOCK.txt"), "w") as f:
            f.write(MOCK_BANNER + "\n")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def append_log(root, stage, event, **kw):
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), stage=stage, event=event,
               prompt_sha256=PR.prompt_sha256(), **kw)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "run_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ----------------------------------------------------------------- data
def load_labelled(verbose=True):
    """The complacency-coded labelled entries, exactly as run_hesitancy.py
    builds them (prepare + axis_gold): 203 entries, text cut at 3,000 chars."""
    d = RH.prepare(read_csv_any(GOLD), verbose=verbose)
    texts, y, meta = RH.axis_gold(d, AXIS, verbose=verbose)
    eid = d.set_index("__row__")["entry_id"].astype(str)
    out = pd.DataFrame({"entry_id": meta["__row__"].map(eid).to_numpy(),
                        "source_row": meta["__row__"].to_numpy(),
                        "text": texts, "y": y})
    if out.entry_id.duplicated().any():
        sys.exit("STOP: duplicate entry_id in the labelled set; cannot key scores by ID.")
    return out


def load_test():
    """The 100 test entries and the five references, built as in
    test_set_v2.main(). Returns (TS module, ids, texts, ref DataFrame)."""
    TS = load_by_path("test_set_v2", "code/tools/test_set_v2.py")
    human, body = TS.IAA.load_coders(CODER_FILES, TS.CODERS)
    cons = TS.load_consensus(CONSENSUS_FILE, CONSENSUS_COL)
    ids = sorted(set.intersection(*[set(h.index) for h in human.values()]))
    if len(ids) != 100 or set(cons.index) != set(ids) or any(len(h) != 100 for h in human.values()):
        sys.exit(f"STOP: entry IDs do not match across files ({len(ids)} common).")
    body = body[~body.index.duplicated()].reindex(ids)
    ref = pd.DataFrame({c: human[c][AXIS].reindex(ids) for c in TS.CODERS})
    ref["consensus"] = cons.reindex(ids)
    ref["majority"] = (ref[TS.CODERS].sum(1) >= 2).astype(int)
    ref = ref.astype(int)
    # same truncation as iaa_agreement.score_here
    entries = pd.DataFrame({"entry_id": ids, "text": [t[:MAX_CHARS] for t in body.values]})
    return TS, ids, entries, ref


def load_corpus_entries():
    """The 7,145 model-classified corpus entries.

    IDs: the model-labelled rows of results/entries_matched.csv, i.e. exactly
    the entries the main analysis classified with a model (gold posts keep
    their human labels and are not scored). Text: run_full_corpus.load_sheet
    on hpv_all_final.csv, the loader the main corpus run used, so cleaning and
    the 3,000-character cut are identical.
    """
    RFC = load_by_path("run_full_corpus", "code/4_scoring/run_full_corpus.py")
    d, _ = RFC.load_sheet(FINAL, 0, relevant_only=True)
    d, _ = RFC.attach_gold(d, GOLD)
    e = pd.read_csv(ENTRIES, low_memory=False, usecols=["item_id", "model", "label_source"])
    e["item_id"] = e.item_id.astype(str)
    ids = sorted(set(e[(e.label_source != "human") & (e.model != "ENSEMBLE")].item_id))
    txt = d.drop_duplicates("item_id").set_index("item_id")["text"]
    miss = [i for i in ids if i not in txt.index]
    if miss:
        sys.exit(f"STOP: {len(miss)} model-classified entries have no text in {FINAL} "
                 f"(first: {miss[:5]})")
    gold_scored = sorted(set(ids) & set(d.loc[d.in_gold, "item_id"]))
    if gold_scored:
        sys.exit(f"STOP: {len(gold_scored)} gold entries are in the model-classified set.")
    return pd.DataFrame({"entry_id": ids, "text": [str(txt[i])[:MAX_CHARS] for i in ids]})


# ----------------------------------------------------------------- store
class ChunkStore:
    """Scores for one (stage, model, condition), as small CSV files.

    Each chunk is written to a .tmp file and renamed, so a session killed
    mid-write leaves no half file. On load, rows whose cond_sha differs from
    the current prompt are ignored, and the first score for an entry wins.
    """

    COLS = ["entry_id", "model", "condition", "cond_sha", "p", "answer_mass",
            "fires", "mock", "scored_at"]

    def __init__(self, root, stage, model, cid):
        self.dir = os.path.join(root, "scores", stage, short(model), cid)
        self.model, self.cid = model, cid
        self.sha = PR.cond_sha(cid)

    def load(self):
        files = sorted(glob.glob(os.path.join(self.dir, "part_*.csv")))
        if not files:
            return pd.DataFrame(columns=self.COLS)
        d = pd.concat([pd.read_csv(f, dtype={"entry_id": str}) for f in files],
                      ignore_index=True)
        stale = int((d.cond_sha != self.sha).sum())
        if stale:
            print(f"    [{short(self.model)}/{self.cid}] ignoring {stale} rows "
                  f"scored with a different prompt")
        return d[d.cond_sha == self.sha].drop_duplicates("entry_id")

    def write(self, rows):
        os.makedirs(self.dir, exist_ok=True)
        name = f"part_{time.time_ns()}_{os.getpid()}.csv"
        path = os.path.join(self.dir, name)
        pd.DataFrame(rows, columns=self.COLS).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)


class MockScorer:
    """Random P(Yes), deterministic per (model, question, post)."""

    def __init__(self, model_id):
        self.model_id = model_id
        self.cache_tag = "MOCK"

    def score(self, pairs):
        out = []
        for post, q in pairs:
            h = hashlib.md5(f"{self.model_id}||{q}||{post}".encode()).hexdigest()
            v = np.random.default_rng(int(h[:8], 16)).random()
            out.append({"fires": bool(v > 0.5), "p": float(v), "answer_mass": 1.0})
        return out


def make_scorer(model_id, mock, batch_size, dtype="bfloat16", load_4bit=False):
    if mock:
        return MockScorer(model_id)
    return RH.LLMScorer(model_id, batch_size, dtype=dtype, load_4bit=load_4bit)


def free(scorer):
    del scorer
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


def missing(root, stage, entries, models, cids=None):
    """{(model, cid): n_missing} for every block that is not complete."""
    cids = cids or list(PR.CONDITIONS)
    want = set(entries.entry_id)
    out = {}
    for m in models:
        for cid in cids:
            have = set(ChunkStore(root, stage, m, cid).load().entry_id)
            n = len(want - have)
            if n:
                out[(m, cid)] = n
    return out


def score_stage(root, stage, entries, models, mock, batch_size, chunk_size,
                dtype="bfloat16", load_4bit=False):
    """Score every (entry, condition) for each model, skipping what is stored.
    Entries go shortest-first (as run_full_corpus.py does) so batches pad
    little; results are keyed by entry ID, so order does not matter."""
    order = entries.assign(n=entries.text.str.len()).sort_values(["n", "entry_id"], kind="stable")
    for m in models:
        todo = {}
        for cid in PR.CONDITIONS:
            have = set(ChunkStore(root, stage, m, cid).load().entry_id)
            todo[cid] = order[~order.entry_id.isin(have)]
        n_todo = sum(len(t) for t in todo.values())
        if not n_todo:
            print(f"  [{short(m)}] {stage}: all {len(entries) * len(todo)} passes stored")
            continue
        print(f"  [{short(m)}] {stage}: {n_todo} passes to score "
              f"({len(entries) * len(todo) - n_todo} already stored)")
        t0 = time.time()
        try:
            scorer = make_scorer(m, mock, batch_size, dtype, load_4bit)
        except Exception as e:
            import traceback
            traceback.print_exc()
            append_log(root, stage, "model_load_failed", model=m, error=f"{type(e).__name__}: {e}")
            print(f"  !! FAILED to load {m}: {type(e).__name__}: {e}")
            continue
        append_log(root, stage, "scoring_start", model=m, n_passes=n_todo, mock=mock)
        done = 0
        for cid, t in todo.items():
            store = ChunkStore(root, stage, m, cid)
            q = PR.CONDITIONS[cid]
            for i in range(0, len(t), chunk_size):
                ch = t.iloc[i:i + chunk_size]
                res = scorer.score([(x, q) for x in ch.text])
                now = time.strftime("%Y-%m-%d %H:%M:%S")
                store.write([[e, short(m), cid, store.sha, r["p"], r.get("answer_mass", np.nan),
                              r["fires"], bool(mock), now] for e, r in zip(ch.entry_id, res)])
                done += len(ch)
                el = time.time() - t0
                print(f"    {short(m)} {cid}: {done}/{n_todo} passes, "
                      f"{el / 60:.1f} min, ~{el / done * (n_todo - done) / 60:.1f} min left",
                      flush=True)
        append_log(root, stage, "scoring_done", model=m, n_passes=n_todo,
                   seconds=round(time.time() - t0, 1), mock=mock)
        free(scorer)


def load_scores(root, stage, entries, models):
    """Long -> wide: one row per entry, columns p__<model>__<cid>, mass__..."""
    w = entries[["entry_id"]].copy().set_index("entry_id")
    for m in models:
        for cid in PR.CONDITIONS:
            d = ChunkStore(root, stage, m, cid).load().set_index("entry_id")
            w[f"p__{short(m)}__{cid}"] = d.p.reindex(w.index).astype(float)
            w[f"mass__{short(m)}__{cid}"] = d.answer_mass.reindex(w.index).astype(float)
    return w


def method_scores(w, models):
    """{(model, method): Series of combined scores} from wide P(Yes) columns."""
    out = {}
    for m in models:
        for meth, spec in PR.METHODS.items():
            p = {c: w[f"p__{short(m)}__{c}"].to_numpy() for c in spec["conditions"]}
            out[(short(m), meth)] = pd.Series(PR.combine(meth, p), index=w.index)
    return out


# ----------------------------------------------------------------- gates
def done_path(root, stage):
    return os.path.join(root, stage, "DONE.json")


def require_done(root, stage, what):
    p = done_path(root, stage)
    if not os.path.exists(p):
        sys.exit(f"REFUSED: the {stage} stage has not finished ({p} missing). "
                 f"Run it before {what}.")
    d = json.load(open(p))
    if d.get("prompt_sha256") != PR.prompt_sha256():
        sys.exit(f"REFUSED: {p} was produced with prompt hash {d.get('prompt_sha256')}, "
                 f"but the current prompts hash to {PR.prompt_sha256()}. "
                 f"The prompts changed after the {stage} stage.")
    return d


# ----------------------------------------------------------------- metrics
def matched_threshold(y, score):
    """apply_matched_threshold.py: quantile at 1 - annotator's hesitant rate."""
    return float(np.quantile(np.asarray(score, dtype=float), 1 - np.asarray(y).astype(int).mean()))


def main_m1def_labelled():
    """Existing M1_definition complacency scores on the labelled set, from
    results/llm/predictions.csv, as apply_matched_threshold.py reads them."""
    p = pd.read_csv(PREDS)
    p = p[(p.method == "M1_definition") & (p.axis == AXIS)].copy()
    p["model"] = p.model.map(short)
    return {m: g.drop_duplicates("source_row").set_index("source_row")
            for m, g in p.groupby("model")}


def auc_ci(y, s, n_boot, seed=SEED):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    a = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return a, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)
