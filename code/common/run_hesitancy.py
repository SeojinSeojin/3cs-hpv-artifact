#!/usr/bin/env python3
"""
run_hesitancy.py — post-level HPV vaccine-hesitancy detection, M1 vs M2.

DECISION RULE (identical across methods, so only the prompt set varies)
----------------------------------------------------------------------
Every condition is tested independently against the post. A condition FIRES
when the backend judges it true of the post:

    nli / absa   ENTAILMENT is the argmax NLI relation for (post, hypothesis)
    llm          P("Yes") > P("No") for the yes/no question about the post

    hesitant = 1  <=>  at least one condition fires

M1 supplies 3 conditions, M2 supplies 15. Nothing else differs. The runner
reports precision and recall separately and runs leave-one-facet-out so that a
pure recall inflation from having more conditions is visible rather than
hidden inside macro-F1.

PAIRED TESTING
--------------
M1 and M2 are evaluated on exactly the same posts, so their difference is
tested with McNemar's exact test on the discordant pairs, not with two
independent CIs. Bootstrap CIs are also reported, resampled over posts with a
shared index so the M2-minus-M1 delta CI is paired too.

OUTPUTS (under --outdir)
------------------------
  results.csv          one row per (method x mode x model) cell
  predictions.csv      one row per (post x cell): gold, pred, score, which
                       conditions fired
  facet_stats.csv      per-condition firing rate, precision when it is the
                       only firing condition, and unique-coverage count
  ablation.csv         leave-one-facet-out and single-C-only variants for M2
  paired.csv           McNemar + paired bootstrap for every M1-vs-M2 contrast
  summary.json         everything above in one machine-readable blob
  cache/               scored (model, condition, post) triples, reused across
                       runs so re-running a cell is nearly free
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from hesitancy_prompts import (CS, METHODS, MODES, conditions, FACETS,
                               LLM_ONLY_METHODS)
from models import SWEEPS, spec, check_models
from csv_io import read_csv_any

# --------------------------------------------------------------------- config
COL_TEXT = "body_clean"
SEED = 42
MAX_CHARS = 3000
# Which per-axis value counts as evidence of hesitancy, per SAGE framing.
# Matches HESITANCY_POLE in prompt_ablation_v5_1.py.
HESITANCY_POLE = {"confidence": -1, "complacency": 1, "convenience": -1}

# Bump this whenever SCORING SEMANTICS change (truncation length, firing
# rule, prompt-template construction). Prompt TEXT changes invalidate
# themselves because the text is in the key, but scorer-internal changes do
# not - which is how a max_len fix once shipped without ever running: the
# cache replayed the old scores and the "re-run" was byte-identical.
SCORER_VERSION = "postlevel_hesitancy_v3_maxlen3000"


# ----------------------------------------------------------------------- data
def prepare(df, verbose=True):
    """Clean the corpus once. Per-axis labels are taken later, per axis."""
    d = df.copy()
    d["__row__"] = np.arange(len(d))
    d = d[d[COL_TEXT].apply(lambda s: isinstance(s, str) and bool(s.strip()))]
    if "is_augmented" in d.columns:
        aug = pd.to_numeric(d["is_augmented"], errors="coerce").fillna(0)
        n = int((aug != 0).sum())
        if n:
            d = d[aug == 0]
            if verbose:
                print(f"  excluded {n} augmented rows")
    before = len(d)
    d = d.drop_duplicates(subset=[COL_TEXT], keep="first")
    if verbose and before != len(d):
        print(f"  dropped {before - len(d)} duplicate-text rows")
    d = d.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return d


def axis_gold(d, c, verbose=True):
    """Binary labels for ONE 3Cs axis.

    Each axis is its own classification task on its own annotated subset:
    positive = the axis sits on its hesitancy pole, negative = the opposite
    pole, unannotated rows are dropped. Axis subsets differ in size, so the
    three tasks are never pooled and never averaged into a single number
    without saying so.
    """
    if c not in d.columns:
        return None, None, None
    v = pd.to_numeric(d[c], errors="coerce")
    keep = v.notna()
    sub = d[keep]
    y = (v[keep] == HESITANCY_POLE[c]).astype(int).to_numpy()
    texts = [str(t)[:MAX_CHARS] for t in sub[COL_TEXT]]
    meta = pd.DataFrame({"__row__": sub["__row__"].to_numpy(), "text": texts})
    if verbose:
        print(f"  {c:<12} n={len(y):<5} hesitant({HESITANCY_POLE[c]:+d})="
              f"{y.mean():.1%}  [{int(y.sum())} pos / {int((1-y).sum())} neg]")
    return texts, y, meta


def limit_axis(texts, y, meta, n):
    """Subsample ONE axis to n posts, keeping both classes.

    `--limit` used to slice the first n rows of the file, before the per-axis
    split. Annotation is sparse and uneven per axis, so the head of the file
    gave 1-3 labelled posts per axis, all of one class, and every axis was
    dropped. Sampling per axis instead keeps a smoke test a smoke test.

    Deterministic: first n//2 of each class in file order, no RNG.
    """
    y = np.asarray(y)
    pos = [i for i in range(len(y)) if y[i] == 1]
    neg = [i for i in range(len(y)) if y[i] == 0]
    half = max(1, n // 2)
    take = sorted(pos[:half] + neg[:n - min(half, len(pos))])[:n]
    if not take:
        return texts, y, meta
    return ([texts[i] for i in take], y[take],
            meta.iloc[take].reset_index(drop=True))


def axis_gold_report(c, y, suffix=""):
    print(f"  {c:<12} n={len(y):<5} hesitant({HESITANCY_POLE[c]:+d})="
          f"{y.mean():.1%}  [{int(y.sum())} pos / {int((1 - y).sum())} neg]"
          f"{suffix}")


# -------------------------------------------------------------------- caching
def _record_tag(cache, model_id, tag):
    """Write cache/manifest.json so offline analysis never has to guess the
    scorer tag. The tag already encodes the mode (llm:... / nli:...), so the
    model id alone is a sufficient key."""
    if not getattr(cache, "path", None) or not tag:
        return
    d = os.path.dirname(cache.path) or "."
    p = os.path.join(d, "manifest.json")
    try:
        man = json.load(open(p)) if os.path.exists(p) else {}
    except Exception:
        man = {}
    man[model_id] = tag
    try:
        os.makedirs(d, exist_ok=True)
        json.dump(man, open(p, "w"), indent=1)
    except Exception:
        pass


class Cache:
    """Flat JSON cache keyed by (scorer version, model, condition, post)."""

    def __init__(self, path):
        self.path = path
        self.d = {}
        self.dirty = 0
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    self.d = json.load(f)
                print(f"  cache: {len(self.d)} entries from {path}")
            except Exception as e:
                print(f"  cache unreadable ({e}), starting empty")

    @staticmethod
    def key(model, cond_text, text, tag=""):
        """tag carries the scorer's own config (truncation length, answer
        forcing mode). Without it, changing how a model is invoked silently
        reuses scores produced under the old configuration."""
        raw = (f"{SCORER_VERSION}||{model}||{tag}||{cond_text}"
               f"||{text[:MAX_CHARS]}")
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        self.dirty += 1
        if self.dirty >= 2000:
            self.flush()

    def flush(self):
        if not self.path or not self.dirty:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.d, f)
        os.replace(tmp, self.path)
        self.dirty = 0


# ------------------------------------------------------------- NLI/ABSA backend
def _norm(x):
    return str(x).strip().lower().replace("_", " ").replace("-", " ")


def resolve_relations(config):
    """Map a checkpoint's native NLI head onto {entailment, ...}.

    Handles 3-way (entailment/neutral/contradiction) and 2-way zero-shot
    (entailment/not_entailment) heads. A condition is TRUE iff ENTAILMENT is
    the argmax relation, which works for both.
    """
    id2label = {int(k): str(v) for k, v in dict(config.id2label).items()}
    found = {}
    for i, raw in id2label.items():
        lab = _norm(raw)
        if "not entail" in lab or "non entail" in lab:
            found["not_entailment"] = i
        elif "entail" in lab:
            found["entailment"] = i
        elif "neutral" in lab:
            found["neutral"] = i
        elif "contrad" in lab:
            found["contradiction"] = i
    if "entailment" not in found:
        raise ValueError(f"no entailment label in id2label={id2label}")
    return found


class NLIScorer:
    """Encoder NLI backend. A condition fires when ENTAILMENT is the argmax
    relation for (post, hypothesis). Works for both 3-way heads
    (entail/neutral/contradict) and 2-way zero-shot heads."""

    def __init__(self, model_id, batch_size=16, device=None, fp16=True):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.model_id = model_id
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, torch_dtype=dtype).to(self.device).eval()
        self.rel = resolve_relations(self.model.config)
        self.ent_id = self.rel["entailment"]
        # BUG FIX. `tok.model_max_length` is frequently a sentinel
        # (1e30) when tokenizer_config.json does not set it, so
        # min(model_max_length, 4096) silently returned 4096 and fed
        # 512-token-trained DeBERTa checkpoints sequences 8x longer than they
        # were trained on. Trust the model config's position limit first, and
        # only then the tokenizer.
        cfg = int(getattr(self.model.config, "max_position_embeddings", 0) or 0)
        tokmax = int(getattr(self.tok, "model_max_length", 0) or 0)
        cands = [v for v in (cfg, tokmax) if 0 < v <= 8192]
        self.max_len = min(cands) if cands else 512
        self.n_scored = 0
        self.n_truncated = 0
        self.cache_tag = f"nli:maxlen={self.max_len}"
        print(f"  [{model_id}] max_len={self.max_len} "
              f"(config={cfg or 'n/a'}, tokenizer={tokmax or 'n/a'})")
        print(f"  [{model_id}] device={self.device} relations={self.rel}")

    def score(self, pairs):
        """pairs: list of (premise, hypothesis). Returns list of dicts."""
        torch = self.torch
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            # Track truncation: a post cut at the model's limit may have its
            # hesitancy evidence removed before the model ever sees it, which
            # looks like a prompt failure and is not one.
            raw = self.tok([p for p, _ in chunk], [h for _, h in chunk],
                           truncation=False)["input_ids"]
            self.n_scored += len(raw)
            self.n_truncated += sum(len(r) > self.max_len for r in raw)
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk],
                           return_tensors="pt", truncation=True,
                           max_length=self.max_len, padding=True).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            argmax = probs.argmax(axis=-1)
            for p, a in zip(probs, argmax):
                out.append({"fires": bool(int(a) == self.ent_id),
                            "p": float(p[self.ent_id])})
        return out


# ----------------------------------------------------------------- LLM backend
LLM_SYSTEM = (
    "You are a careful annotator labelling Reddit posts for a public-health "
    "study of HPV vaccine hesitancy. You answer one yes/no question at a "
    "time about a single post. Judge only what the post itself says or "
    "clearly implies. Do not infer beyond the text and do not use outside "
    "knowledge about the author. Answer with exactly one word: Yes or No."
)

LLM_USER = """Post:
\"\"\"
{post}
\"\"\"

Question: {question}

Answer Yes or No."""


class LLMScorer:
    """Generative LLM as a binary condition judge.

    Rather than sampling text and parsing it, the assistant turn is prefilled
    and the next-token distribution is read directly, comparing the logits of
    the Yes and No continuations. One forward pass per condition, fully
    deterministic, and it yields a continuous P(Yes) for ranking metrics.

    THE FAILURE MODE THIS GUARDS AGAINST
    ------------------------------------
    Reading the last position only works if the answer actually belongs
    there. It does not, for two common cases:

      Qwen3.x   thinks by default, so position 0 starts a <think> block
      gpt-oss   uses the harmony format and opens an `analysis` channel first

    Both produce a *plausible-looking* P(Yes) that is really noise, because
    "Yes" and "No" hold almost no probability mass at that position. So every
    score carries `answer_mass` = P(Yes tokens) + P(No tokens) BEFORE
    renormalisation. High mass (>0.5) means the model really is answering
    there. Low mass means the readout position is wrong and the number is
    junk. Run --probe-llm on any new model before trusting a full sweep.
    """

    HARMONY_FINAL = "<|channel|>final<|message|>"

    def __init__(self, model_id, batch_size=8, device=None, dtype="bfloat16",
                 load_4bit=False, think=None):
        import torch
        from models import spec, infer_think, load_lm
        self.torch = torch
        self.model_id = model_id
        self.batch_size = batch_size
        self.spec = spec(model_id)
        self.think = think or (self.spec["think"] if self.spec["think"] != "auto"
                               else infer_think(model_id))
        # Shared loader: version preflight, causal/image-text-to-text fallback,
        # and dtype="auto" for checkpoints that ship their own quantisation.
        self.tok, self.model = load_lm(model_id, dtype=dtype,
                                       load_4bit=load_4bit)

        self.yes_ids = self._variants(["Yes", " Yes", "YES", "yes", " yes"])
        self.no_ids = self._variants(["No", " No", "NO", "no", " no"])
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("could not resolve Yes/No token ids")
        self.cache_tag = f"llm:think={self.think}"
        print(f"  [{model_id}] lab={self.spec['lab']} "
              f"answer-forcing={self.think} "
              f"|yes|={len(self.yes_ids)} |no|={len(self.no_ids)}")

    def _variants(self, words):
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if t:
                ids.add(t[0])
        return sorted(ids)

    def _prompt(self, post, question):
        msgs = [{"role": "system", "content": LLM_SYSTEM},
                {"role": "user", "content": LLM_USER.format(
                    post=post, question=question)}]
        base = dict(tokenize=False, add_generation_prompt=True)

        if self.think in ("qwen", "gemma"):
            # Template flag is the clean way; fall back to the text marker.
            try:
                return self.tok.apply_chat_template(
                    msgs, enable_thinking=False, **base)
            except TypeError:
                s = self.tok.apply_chat_template(msgs, **base)
                if "<think>" in s and not s.rstrip().endswith("</think>"):
                    s += "</think>\n\n"
                return s

        s = self.tok.apply_chat_template(msgs, **base)

        if self.think == "harmony":
            # The generation prompt stops after the assistant header, where
            # gpt-oss would open its analysis channel. Force the final channel
            # so the next token is the answer itself.
            if "<|channel|>" not in s.split("<|start|>assistant")[-1]:
                s += self.HARMONY_FINAL
        return s

    def score(self, pairs):
        """pairs: list of (post, question). Returns list of dicts."""
        torch = self.torch
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            prompts = [self._prompt(p, q) for p, q in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=4096).to(self.model.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            p_y = probs[:, self.yes_ids].sum(dim=-1)
            p_n = probs[:, self.no_ids].sum(dim=-1)
            mass = (p_y + p_n).cpu().numpy()
            # Renormalise over the two answer options only.
            frac = (p_y / (p_y + p_n).clamp_min(1e-9)).cpu().numpy()
            for v, m in zip(frac, mass):
                out.append({"fires": bool(v > 0.5), "p": float(v),
                            "answer_mass": float(m)})
        return out

    def probe(self, post, question, n_tokens=24):
        """Diagnostic: what does the model actually emit at the readout slot?

        Prints the forced prompt tail, the top tokens at the answer position,
        and a short greedy continuation. Use this on any model whose
        answer_mass comes back low.
        """
        torch = self.torch
        s = self._prompt(post, question)
        enc = self.tok(s, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)[0]
            gen = self.model.generate(**enc, max_new_tokens=n_tokens,
                                      do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        top = torch.topk(probs, 8)
        cont = self.tok.decode(gen[0][enc["input_ids"].shape[1]:],
                               skip_special_tokens=False)
        mass = float(probs[self.yes_ids].sum() + probs[self.no_ids].sum())
        print(f"    prompt tail  ...{s[-90:]!r}")
        print(f"    top tokens   " + ", ".join(
            f"{self.tok.decode([int(i)])!r}:{float(p):.3f}"
            for p, i in zip(top.values, top.indices)))
        print(f"    greedy cont  {cont[:120]!r}")
        print(f"    answer_mass  {mass:.3f}"
              + ("" if mass > 0.5 else "   <-- LOW: readout position is wrong"))
        return mass


def probe_models(args, d, axes):
    """--probe-llm: does the model answer where we read, and does it DISCRIMINATE?

    Two different failures, and answer_mass only catches the first:

      1. readout position wrong -> answer_mass near 0, the number is noise
      2. readout position right, model degenerate -> answer_mass near 1.0 and
         P(Yes) pinned at the same value for every post. Looks healthy in the
         first version of this probe, produces a classifier that predicts one
         class for all 556 posts, and macro-F1 then reports that as ~0.47.

    So this probes ONE KNOWN-POSITIVE AND ONE KNOWN-NEGATIVE per axis and
    prints the gap between them. Labels are used only to pick the two posts;
    nothing is scored, fitted or written.
    """
    from hesitancy_prompts import conditions

    picks = {}
    for c in axes:
        t, y, m = axis_gold(d, c, verbose=False)
        if y is None or len(np.unique(y)) < 2:
            print(f"  {c}: cannot pick a labelled pair (single class); "
                  f"probing head posts instead")
            head = [str(x)[:MAX_CHARS] for x in d[COL_TEXT].tolist()[:2]]
            picks[c] = [("?", h) for h in head]
            continue
        ipos = int(np.argmax(y == 1))
        ineg = int(np.argmax(y == 0))
        picks[c] = [("HESITANT", t[ipos]), ("not hesitant", t[ineg])]

    print(f"\n{'=' * 72}\nPROBE: answer-position readout + discrimination"
          f"\n{'=' * 72}")

    verdict = []
    for model_id in args.llm_models:
        print(f"\n{'-' * 72}\n{model_id}\n{'-' * 72}")
        try:
            scorer = LLMScorer(model_id, 1, dtype=args.llm_dtype,
                               load_4bit=args.load_4bit)
        except Exception as e:
            import traceback
            print(f"  FAILED to load: {type(e).__name__}: {e}")
            traceback.print_exc()
            verdict.append((model_id, None, None, "load failed"))
            continue

        masses, gaps = [], []
        for c in axes:
            q = conditions("M1_definition", "llm", c)[0]["text"]
            print(f"\n  [{c}]")
            if c == axes[0]:
                # Dump one prompt IN FULL, once. A mangled chat template is
                # invisible in a 90-character tail.
                print("  ---- full prompt as the model sees it ----")
                print(scorer._prompt(picks[c][0][1], q))
                print("  ------------------------------------------")
            row = {}
            for gold_label, post in picks[c]:
                try:
                    r = scorer.score([(post, q)])[0]
                except Exception as e:
                    print(f"    PROBE FAILED: {type(e).__name__}: {str(e)[:300]}")
                    continue
                masses.append(r["answer_mass"])
                row[gold_label] = r["p"]
                print(f"    gold={gold_label:<13} P(Yes)={r['p']:.3f}   "
                      f"answer_mass={r['answer_mass']:.3f}")
            if "HESITANT" in row and "not hesitant" in row:
                gap = row["HESITANT"] - row["not hesitant"]
                gaps.append(gap)
                flag = "" if gap > 0.05 else "   <-- NO SEPARATION"
                print(f"    gap (hesitant - not)  {gap:+.3f}{flag}")

        mean_mass = sum(masses) / len(masses) if masses else 0.0
        mean_gap = sum(gaps) / len(gaps) if gaps else None
        if not masses:
            note = "probe failed"
        elif mean_mass <= 0.5:
            note = "READOUT WRONG — fix `think` in models.py"
        elif mean_gap is None:
            note = "readout ok, separation untested"
        elif mean_gap <= 0.05:
            note = "DEGENERATE — answers the same regardless of the post"
        else:
            note = "ok"
        verdict.append((model_id, mean_mass, mean_gap, note))

        del scorer
        try:
            import torch, gc
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass

    print(f"\n{'=' * 72}\nVERDICT\n{'=' * 72}")
    for model_id, mass, gap, note in verdict:
        ms = "  n/a " if mass is None else f"{mass:6.3f}"
        gs = "  n/a " if gap is None else f"{gap:+6.3f}"
        print(f"  mass {ms}  gap {gs}   {model_id:<40} {note}")
    print("\n  mass > 0.5: the model answers where we read it.")
    print("  gap  > 0   : it answers DIFFERENTLY for a hesitant post than for")
    print("               a non-hesitant one. A high mass with a zero gap is")
    print("               the trap: it looks healthy and classifies nothing.")
    return 0 if all(v[1] and v[1] > 0.5 and v[2] and v[2] > 0.05
                    for v in verdict) else 1


# ----------------------------------------------------------------- evaluation
def prf(y, pred):
    """Confusion counts plus precision/recall/F1 for BOTH classes.

    macro_f1 averages the positive and negative F1. On a skewed axis that is
    the honest headline: f1 alone can look fine while the minority class is
    never predicted at all.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    p0 = tn / (tn + fn) if tn + fn else 0.0
    r0 = tn / (tn + fp) if tn + fp else 0.0
    f0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r, f1=f1,
                f1_neg=f0, macro_f1=(f1 + f0) / 2,
                accuracy=(tp + tn) / max(len(y), 1),
                pred_positive_rate=float(pred.mean()))


def pool_scores(probs):
    """Continuous ranking scores from per-condition probabilities.

    max        max_j p_j. This is what the OR decision rule mirrors, BUT the
               expected max grows with the number of conditions, so comparing
               M1 (3 conditions) to M2 (15) on max-pooled AUC penalises M2 for
               its condition count rather than its prompt quality. That is the
               same confound the harness exists to expose, leaking into the
               metric that was supposed to be immune to it.

    noisy_or   1 - prod_j (1 - p_j). Still monotone in "some condition fired",
               but it aggregates evidence instead of taking an extreme order
               statistic, so it is far less sensitive to how many conditions
               there are. Use this for any M1-vs-M2 AUC comparison.

    mean       mean_j p_j. Reported only as a sanity check; it dilutes badly
               when most conditions are irrelevant to a given post.
    """
    eps = 1e-12
    return {
        "max": probs.max(axis=1),
        "noisy_or": 1.0 - np.prod(np.clip(1.0 - probs, eps, 1.0), axis=1),
        "mean": probs.mean(axis=1),
    }


def cross_fitted_threshold(y, score, folds=5, seeds=(42, 7, 1234)):
    """Out-of-fold macro-F1 from a tuned threshold on the continuous score.

    Picking the best threshold on all the data and reporting its F1 is
    optimistic. This selects the threshold inside each training fold and
    scores the held-out fold, so the number is honest. It is a DIAGNOSTIC of
    how much headroom the ranking has, not the native OR classifier.
    """
    y = np.asarray(y)
    score = np.asarray(score)
    if len(np.unique(y)) < 2:
        return dict(oof_macro_f1=float("nan"), oof_macro_f1_std=float("nan"),
                    median_threshold=float("nan"))
    # Threshold selection needs enough training points per fold to be
    # meaningful. Below this, the "headroom" is selection noise and reliably
    # comes out negative, which reads as a real finding and is not one.
    minority = int(min((y == 1).sum(), (y == 0).sum()))
    if len(y) < 100 or minority < 25:
        return dict(oof_macro_f1=float("nan"), oof_macro_f1_std=float("nan"),
                    median_threshold=float("nan"),
                    oof_skipped=f"n={len(y)}, minority={minority}: too small "
                                f"for {folds}-fold threshold selection")
    per_seed, thr_used = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        parts = np.array_split(idx, folds)
        pred = np.zeros(len(y), dtype=int)
        for f in range(folds):
            te = parts[f]
            tr = np.concatenate([parts[g] for g in range(folds) if g != f])
            # Candidates come from the TRAINING fold only. This used to be
            # computed once, outside both loops, from the whole score vector:
            # the held-out fold's scores shaped the candidate grid it was then
            # evaluated on. Small effect, but it is test information in the
            # selection step, and ensemble.py and aggregate.py both already
            # do it the right way -- this was the odd one out.
            cand = np.unique(np.quantile(score[tr], np.linspace(0.01, 0.99, 99)))
            best, best_f1 = cand[0], -1.0
            for t in cand:
                v = prf(y[tr], (score[tr] > t).astype(int))["macro_f1"]
                if v > best_f1:
                    best, best_f1 = t, v
            pred[te] = (score[te] > best).astype(int)
            thr_used.append(best)
        per_seed.append(prf(y, pred)["macro_f1"])
    return dict(oof_macro_f1=float(np.mean(per_seed)),
                oof_macro_f1_std=float(np.std(per_seed)),
                median_threshold=float(np.median(thr_used)))


def ranking(y, score):
    """Threshold-free quality: ROC-AUC and average precision.

    Use these to compare prompts independently of where each method's
    decision rule happens to put the operating point.
    """
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
        if len(np.unique(y)) < 2:
            return dict(roc_auc=float("nan"), average_precision=float("nan"))
        return dict(roc_auc=float(roc_auc_score(y, score)),
                    average_precision=float(average_precision_score(y, score)))
    except Exception:
        return dict(roc_auc=float("nan"), average_precision=float("nan"))


def boot_ci(y, pred, n=2000, seed=SEED, metric="macro_f1"):
    """Percentile bootstrap CI over posts for a single method."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(prf(y[idx], pred[idx])[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_boot(y, pa, pb, n=2000, seed=SEED, metric="macro_f1"):
    """Paired bootstrap on the b-minus-a delta, resampling posts jointly."""
    rng = np.random.default_rng(seed)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    d = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        d.append(prf(y[idx], pb[idx])[metric] - prf(y[idx], pa[idx])[metric])
    d = np.asarray(d)
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float((d <= 0).mean()))


def mcnemar(y, pa, pb):
    """Exact McNemar on correctness of two classifiers over the same posts."""
    ca = (np.asarray(pa) == np.asarray(y))
    cb = (np.asarray(pb) == np.asarray(y))
    b = int((ca & ~cb).sum())   # a right, b wrong
    c = int((~ca & cb).sum())   # a wrong, b right
    n = b + c
    if n == 0:
        return dict(n01=b, n10=c, p_value=1.0, note="no discordant pairs")
    try:
        from scipy.stats import binomtest
        p = float(binomtest(c, n, 0.5).pvalue)
    except Exception:
        from math import comb
        tail = sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
        p = float(min(1.0, 2 * tail))
    return dict(n01=b, n10=c, p_value=p,
                note="n10 = M2 correct where M1 wrong")


# ----------------------------------------------------------------------- run
def score_cell(scorer, cache, model_id, texts, conds, verbose=True):
    """Return fires[n_posts, n_conds] (bool) and probs[n_posts, n_conds]."""
    n, k = len(texts), len(conds)
    fires = np.zeros((n, k), dtype=bool)
    probs = np.zeros((n, k), dtype=float)
    # NaN for encoder NLI, which has no analogue of an answer position.
    mass = np.full((n, k), np.nan, dtype=float)

    tag = getattr(scorer, "cache_tag", "")
    _record_tag(cache, model_id, tag)
    rationales = [""] * n
    todo, todo_pos = [], []
    for j, cond in enumerate(conds):
        for i, t in enumerate(texts):
            kk = Cache.key(model_id, cond["text"], t, tag)
            hit = cache.get(kk)
            if hit is None:
                todo.append((t, cond["text"]))
                todo_pos.append((i, j, kk))
            else:
                fires[i, j] = hit["fires"]
                probs[i, j] = hit["p"]
                mass[i, j] = hit.get("answer_mass", np.nan)
                if hit.get("rationale") and j == 0:
                    rationales[i] = hit["rationale"]

    if todo:
        if verbose:
            print(f"    scoring {len(todo)} new pairs "
                  f"({n} posts x {k} conditions, "
                  f"{n * k - len(todo)} cached)")
        t0 = time.time()
        res = scorer.score(todo)
        for (i, j, kk), r in zip(todo_pos, res):
            fires[i, j] = r["fires"]
            probs[i, j] = r["p"]
            mass[i, j] = r.get("answer_mass", np.nan)
            if r.get("rationale") and j == 0:
                rationales[i] = r["rationale"]
            cache.put(kk, r)
        cache.flush()
        if verbose:
            print(f"    done in {time.time() - t0:.1f}s")
    elif verbose:
        print(f"    all {n * k} pairs cached")

    return fires, probs, mass, rationales


def facet_stats(conds, fires, y):
    """Per-condition diagnostics: how often it fires, how right it is, and how
    much of the method's coverage it alone provides."""
    rows = []
    any_other = []
    for j in range(len(conds)):
        mask = np.ones(len(conds), dtype=bool)
        mask[j] = False
        any_other.append(fires[:, mask].any(axis=1) if len(conds) > 1
                         else np.zeros(len(y), dtype=bool))
    for j, c in enumerate(conds):
        f = fires[:, j]
        only = f & ~any_other[j]
        rows.append(dict(
            condition_id=c["id"], c=c["c"], name=c["name"],
            fire_rate=float(f.mean()),
            n_fired=int(f.sum()),
            precision_when_fired=float(y[f].mean()) if f.any() else float("nan"),
            n_unique_coverage=int(only.sum()),
            precision_unique=float(y[only].mean()) if only.any() else float("nan"),
            source=c["source"], text=c["text"]))
    return rows


def main():
    ap = argparse.ArgumentParser(
        description="Post-level HPV vaccine-hesitancy detection: naive 3Cs "
                    "prompting (M1) vs facet-decomposed 3Cs prompting (M2).")
    ap.add_argument("gold_csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--modes", nargs="+", default=["nli", "absa"], choices=MODES)
    ap.add_argument("--nli-models", nargs="+", default=[
        "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
        "tasksource/deberta-base-long-nli",
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    ], help="encoder NLI checkpoints for the nli/absa modes")
    ap.add_argument("--llm-models", nargs="+", default=[],
                    help="generative checkpoints for --modes llm. Accepts a "
                         "sweep name (default/small/large) as shorthand.")
    ap.add_argument("--check-models", action="store_true",
                    help="preflight every repo (exists? gated?) then exit. "
                         "Run this before any long sweep.")
    ap.add_argument("--probe-llm", action="store_true",
                    help="for each LLM, print what it actually emits at the "
                         "answer position, then exit. Run this before "
                         "trusting a new model's numbers.")
    ap.add_argument("--axes", nargs="+", default=CS, choices=CS,
                    help="which 3Cs classifiers to build. Each is a separate "
                         "binary task on its own annotated subset.")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N posts only; use for smoke tests")
    ap.add_argument("--nli-batch-size", type=int, default=32)
    ap.add_argument("--llm-batch-size", type=int, default=8)
    ap.add_argument("--load-4bit", action="store_true",
                    help="4-bit quantised loading for large generative models")
    ap.add_argument("--llm-dtype", default="bfloat16")
    ap.add_argument("--cot", action="store_true",
                    help="LLM arm reasons before answering, instead of the "
                         "single-token readout. ~10x slower; pair with "
                         "--shots and 1-condition methods.")
    ap.add_argument("--shots", type=int, default=0,
                    help="few-shot exemplars per axis. They are drawn from a "
                         "held-out pool and REMOVED from evaluation, so n "
                         "drops by this many.")
    ap.add_argument("--cot-max-new-tokens", type=int, default=160)
    ap.add_argument("--exemplars", default=None,
                    help="expert-written rationale worksheet from "
                         "make_exemplars.py. Strongly preferred over the "
                         "auto-generated rationales, which state a "
                         "conclusion rather than show the reasoning.")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--cache", default=None,
                    help="cache json path (default <outdir>/cache/scores.json)")
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()

    # "--llm-models default" expands to the curated cross-lab sweep.
    expanded = []
    for m in args.llm_models:
        expanded.extend(SWEEPS[m] if m in SWEEPS else [m])
    args.llm_models = expanded

    if args.check_models:
        ids = list(args.nli_models) + list(args.llm_models)
        print(f"preflight on {len(ids)} repos\n")
        bad = 0
        for r in check_models(ids):
            ok = r["status"] == "ok"
            bad += (not ok)
            print(f"{'  ' if ok else '!!'} {r['status']:<10} "
                  f"{r['model_id']:<48} {r.get('lab',''):<10} "
                  f"{r.get('detail','')}")
        print(f"\n{len(ids) - bad} ok, {bad} need attention")
        sys.exit(1 if bad else 0)

    os.makedirs(args.outdir, exist_ok=True)
    cache_path = args.cache or os.path.join(args.outdir, "cache", "scores.json")
    cache = Cache(cache_path)

    print(f"\n{'=' * 72}\nLOADING DATA\n{'=' * 72}")
    df = read_csv_any(args.gold_csv)
    if COL_TEXT not in df.columns:
        sys.exit(f"'{COL_TEXT}' not found. Columns: {list(df.columns)}")
    d = prepare(df)
    if args.limit:
        print(f"  --limit {args.limit} (applied PER AXIS, class-balanced)")

    axes = [c for c in args.axes if c in d.columns]
    missing = [c for c in args.axes if c not in d.columns]
    if missing:
        print(f"  WARNING: no column for {missing}; skipping those axes")
    if not axes:
        sys.exit(f"none of {args.axes} present. Columns: {list(d.columns)}")

    if args.probe_llm:
        sys.exit(probe_models(args, d, axes))

    print("\n  three independent per-axis tasks:")
    gold = {}
    for c in axes:
        t, y, m = axis_gold(d, c)
        if y is not None and args.limit:
            t, y, m = limit_axis(t, y, m, args.limit)
            axis_gold_report(c, y, suffix=f" (limited to {args.limit})")
        if y is None or len(np.unique(y)) < 2:
            print(f"  {c}: only one class present, skipping")
            continue
        gold[c] = (t, y, m)
    if not gold:
        sys.exit("no usable axis — annotation for these axes is sparse, so a "
                 "head-of-file subset can miss a class entirely. Drop --limit, "
                 "or raise it.")

    nli_modes = [m for m in args.modes if m in ("nli", "absa")]
    llm_modes = [m for m in args.modes if m == "llm"]
    plan = ([(m, args.nli_models, "nli") for m in nli_modes] +
            [(m, args.llm_models, "llm") for m in llm_modes])

    results, all_preds, all_facets, all_ablation = [], [], [], []
    pred_store = {}
    failed_models = []

    for mode, models, kind in plan:
        if not models:
            print(f"\n  skipping mode {mode}: no models given")
            continue
        for model_id in models:
            print(f"\n{'=' * 72}\nMODE={mode}  MODEL={model_id}\n{'=' * 72}")
            try:
                if kind == "nli":
                    scorer = NLIScorer(model_id, args.nli_batch_size)
                elif args.cot:
                    from cot_scorer import CoTScorer
                    scorer = CoTScorer(
                        model_id, max(1, args.llm_batch_size // 2),
                        dtype=args.llm_dtype, load_4bit=args.load_4bit,
                        max_new_tokens=args.cot_max_new_tokens)
                else:
                    scorer = LLMScorer(model_id, args.llm_batch_size,
                                       dtype=args.llm_dtype,
                                       load_4bit=args.load_4bit)
            except Exception as e:
                import traceback
                print(f"  FAILED to load {model_id}: {type(e).__name__}: {e}")
                traceback.print_exc()
                failed_models.append((model_id, f"{type(e).__name__}: {e}"))
                continue

            for c, (texts, y, meta) in gold.items():
                # Few-shot exemplars are held out of evaluation entirely.
                if args.cot and (args.exemplars or args.shots):
                    if args.exemplars:
                        from cot_scorer import load_exemplars
                        ex_idx, block = load_exemplars(
                            args.exemplars, c,
                            meta["__row__"].to_numpy(), texts)
                    else:
                        from cot_scorer import build_exemplars
                        print("    NOTE: using auto-generated rationales. "
                              "They state conclusions rather than show "
                              "reasoning; --exemplars is preferred.")
                        ex_idx, block = build_exemplars(texts, y, c,
                                                        args.shots)
                    if len(ex_idx) == 0:
                        print(f"    no exemplars matched for {c}")
                    keep = np.ones(len(y), dtype=bool)
                    if len(ex_idx):
                        keep[ex_idx] = False
                    texts = [t for t, k in zip(texts, keep) if k]
                    y = y[keep]
                    meta = meta[keep].reset_index(drop=True)
                    scorer.set_exemplars(block, c)
                    print(f"\n  {len(ex_idx)} exemplars held out of "
                          f"evaluation for {c}")

                print(f"\n  ===== axis: {c}  (n={len(y)}, "
                      f"pos={y.mean():.1%}) =====")
                base = {"all_pos": prf(y, np.ones_like(y)),
                        "majority": prf(y, np.full_like(y, int(y.mean() > .5)))}
                print(f"    baselines: all-positive macro-F1="
                      f"{base['all_pos']['macro_f1']:.3f}  majority="
                      f"{base['majority']['macro_f1']:.3f}")

                for method in args.methods:
                    if method in LLM_ONLY_METHODS and kind != "llm":
                        continue
                    conds = conditions(method, mode, c)
                    rule = "OR" if len(conds) > 1 else "single"
                    print(f"\n    --- {method} ({len(conds)} cond, {rule}) ---")
                    fires, probs, mass, rats = score_cell(
                        scorer, cache, model_id, texts, conds)

                    pred = fires.any(axis=1).astype(int)
                    pooled = pool_scores(probs)
                    score = pooled["noisy_or"] if len(conds) > 1 else probs[:, 0]
                    m = prf(y, pred)
                    m.update(ranking(y, score))
                    for pn, pv in pooled.items():
                        r = ranking(y, pv)
                        m[f"roc_auc_{pn}"] = r["roc_auc"]
                    m.update(cross_fitted_threshold(y, score))
                    am = float(np.nanmean(mass)) if np.isfinite(mass).any() \
                        else float("nan")
                    lo, hi = boot_ci(y, pred, args.bootstrap)
                    cell = dict(axis=c, method=method, mode=mode,
                                model=model_id, lab=spec(model_id)["lab"],
                                n_conditions=len(conds), n=len(y),
                                gold_positive_rate=float(y.mean()),
                                answer_mass=am, ci_low_macro_f1=lo,
                                ci_high_macro_f1=hi,
                                mean_conditions_fired=float(
                                    fires.sum(axis=1).mean()),
                                **m)
                    results.append(cell)
                    pred_store[(c, method, mode, model_id)] = pred

                    print(f"        macro-F1 {m['macro_f1']:.3f} "
                          f"[{lo:.3f},{hi:.3f}]  P={m['precision']:.3f} "
                          f"R={m['recall']:.3f}  AUC={m['roc_auc']:.3f}")
                    if m.get("oof_skipped"):
                        print(f"        threshold headroom skipped "
                              f"({m['oof_skipped']})")
                    else:
                        print(f"        tuned-threshold macro-F1 "
                              f"{m['oof_macro_f1']:.3f} -> headroom "
                              f"{m['oof_macro_f1'] - m['macro_f1']:+.3f}")

                    fired_names = [
                        "|".join(conds[j]["id"]
                                 for j in np.flatnonzero(fires[i]))
                        for i in range(len(texts))]
                    all_preds.append(pd.DataFrame({
                        "source_row": meta["__row__"].to_numpy(),
                        "axis": c, "method": method, "mode": mode,
                        "model": model_id, "gold": y, "pred": pred,
                        "score": score, "n_fired": fires.sum(axis=1),
                        "fired": fired_names,
                        "rationale": rats,
                        "text": meta["text"].to_numpy()}))

                    for r in facet_stats(conds, fires, y):
                        r.update(axis=c, method=method, mode=mode,
                                 model=model_id)
                        all_facets.append(r)

                    if method == "M2_facets" and not args.no_ablation:
                        for j, cc in enumerate(conds):
                            keep = np.ones(len(conds), dtype=bool)
                            keep[j] = False
                            if not keep.any():
                                continue
                            mm = prf(y, fires[:, keep].any(axis=1).astype(int))
                            all_ablation.append(dict(
                                axis=c, mode=mode, model=model_id,
                                variant="leave_one_out", dropped=cc["id"],
                                n_conditions=len(conds) - 1,
                                delta_macro_f1=mm["macro_f1"] - m["macro_f1"],
                                **mm))

            del scorer
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    cache.flush()
    if not results:
        sys.exit("\nNo cells ran. Check --modes / model availability.")

    # ------------------------------------------------------------- reporting
    res = pd.DataFrame(results)
    res.to_csv(os.path.join(args.outdir, "results.csv"), index=False)
    pd.concat(all_preds).to_csv(
        os.path.join(args.outdir, "predictions.csv"), index=False)
    pd.DataFrame(all_facets).to_csv(
        os.path.join(args.outdir, "facet_stats.csv"), index=False)
    abl = pd.DataFrame(all_ablation)
    if len(abl):
        abl.to_csv(os.path.join(args.outdir, "ablation.csv"), index=False)

    # Paired contrasts live WITHIN an axis: the three tasks have different
    # posts and different label distributions, so a contrast never crosses
    # them.
    paired = []
    for (c, mode, model_id) in {(k[0], k[2], k[3]) for k in pred_store}:
        if (c, "M2_facets", mode, model_id) not in pred_store:
            continue
        pb = pred_store[(c, "M2_facets", mode, model_id)]
        yv = gold[c][1]
        for a in ("M1_naive", "M1_definition"):
            if (c, a, mode, model_id) not in pred_store:
                continue
            pa = pred_store[(c, a, mode, model_id)]
            mn = mcnemar(yv, pa, pb)
            dmean, dlo, dhi, p_le0 = paired_boot(yv, pa, pb, args.bootstrap)
            ma, mb = prf(yv, pa), prf(yv, pb)
            paired.append(dict(
                axis=c, mode=mode, model=model_id, baseline=a,
                contrast="M2_facets", n=len(yv),
                macro_f1_baseline=ma["macro_f1"], macro_f1_M2=mb["macro_f1"],
                delta_macro_f1=mb["macro_f1"] - ma["macro_f1"],
                delta_ci_low=dlo, delta_ci_high=dhi,
                delta_precision=mb["precision"] - ma["precision"],
                delta_recall=mb["recall"] - ma["recall"],
                mcnemar_n01=mn["n01"], mcnemar_n10=mn["n10"],
                mcnemar_p=mn["p_value"]))
    pdf = pd.DataFrame(paired)
    if len(pdf):
        pdf.to_csv(os.path.join(args.outdir, "paired.csv"), index=False)

    print_report(res, pdf, abl, pd.DataFrame(all_facets))

    # json.dump happily writes bare NaN/Infinity, which Python reads back but
    # jq, JSON.parse and most other parsers reject outright. Convert to null
    # so summary.json is valid JSON everywhere. NaN is legitimate here (it is
    # what answer_mass means for encoder NLI, which has no answer position),
    # so the value has to survive as null rather than be dropped.
    def _json_safe(o):
        if isinstance(o, float):
            return None if (o != o or o in (float("inf"), float("-inf"))) else o
        if isinstance(o, dict):
            return {k: _json_safe(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_json_safe(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return _json_safe(o.item())
        if isinstance(o, np.ndarray):
            return _json_safe(o.tolist())
        return o

    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(_json_safe({"results": results, "paired": paired,
                              "axes": {c: {"n": int(len(gold[c][1])),
                                           "positive_rate":
                                               float(gold[c][1].mean())}
                                       for c in gold},
                              "failed_models": failed_models,
                              "args": vars(args)}),
                  f, indent=2, default=str, allow_nan=False)
    print(f"\nWrote {args.outdir}/{{results,predictions,facet_stats,"
          f"ablation,paired}}.csv and summary.json")
    # A sweep that silently drops 3 of 4 models still writes a full results
    # table, and the table does not say so. Say so, loudly, at the end.
    if failed_models:
        print(f"\n!! {len(failed_models)} model(s) NEVER RAN — this run is "
              f"not a robustness claim:")
        for m, why in failed_models:
            print(f"     {m}: {why}")


def print_report(res, pdf, abl, facets):
    """Console summary, grouped by axis.

    Never averages across axes: the three tasks have different posts, base
    rates and difficulty, so a single pooled number would be meaningless.
    """
    W = 78
    print(f"\n\n{'=' * W}\nRESULTS BY AXIS\n{'=' * W}")
    print("  Three separate classifiers. Never averaged across axes: the "
          "tasks have\n  different posts, different base rates, and "
          "different difficulty.\n")
    for c, g in res.groupby("axis"):
        n = int(g["n"].iloc[0])
        pr = float(g["gold_positive_rate"].iloc[0])
        print(f"--- {c.upper()}  (n={n}, positive={pr:.1%}) ---")
        t = g[["method", "mode", "model", "n_conditions", "precision",
               "recall", "macro_f1", "roc_auc", "mean_conditions_fired"]].copy()
        t["model"] = t["model"].apply(lambda s: str(s).split("/")[-1][:24])
        print(t.round(3).to_string(index=False))
        print()

    print(f"\n{'=' * W}\nM2 FACET-OR vs SINGLE-PROMPT ARMS, WITHIN EACH AXIS\n{'=' * W}")
    if len(pdf):
        q = pdf[["axis", "mode", "model", "baseline", "macro_f1_baseline",
                 "macro_f1_M2", "delta_macro_f1", "delta_ci_low",
                 "delta_ci_high", "delta_precision", "delta_recall",
                 "mcnemar_p"]].copy()
        q["model"] = q["model"].apply(lambda s: str(s).split("/")[-1][:20])
        for c, g in q.groupby("axis"):
            print(f"\n--- {c} ---")
            print(g.drop(columns=["axis"]).round(3).to_string(index=False))
        print("\n  M2 tests several facets under OR while the M1 arms test "
              "one condition,\n  so recall rising and precision falling is "
              "the expected effect of the extra\n  conditions. Convenience "
              "has 7 facets against confidence's and\n  complacency's 4, so "
              "the size of that effect differs by axis.")
    else:
        print("  (no contrasts)")

    if len(facets):
        print(f"\n\n{'=' * W}\nPER-FACET BEHAVIOUR (M2, within its own axis)\n{'=' * W}")
        f2 = facets[facets["method"] == "M2_facets"]
        for c, g in f2.groupby("axis"):
            gg = (g.groupby(["condition_id", "name"])
                  [["fire_rate", "precision_when_fired", "n_unique_coverage"]]
                  .mean().reset_index().sort_values("fire_rate",
                                                    ascending=False))
            print(f"\n--- {c} ---")
            print(gg.round(3).to_string(index=False))
            dead = gg[gg["fire_rate"] < 0.005]["condition_id"].tolist()
            if dead:
                print(f"  never fires: {', '.join(dead)}")

    if len(abl):
        print(f"\n\n{'=' * W}\nLEAVE-ONE-FACET-OUT (positive delta = dropping it HELPED)\n{'=' * W}")
        for c, g in abl.groupby("axis"):
            gg = (g.groupby("dropped")[["delta_macro_f1", "precision",
                                        "recall"]]
                  .mean().reset_index().sort_values("delta_macro_f1"))
            print(f"\n--- {c} ---")
            print(gg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()