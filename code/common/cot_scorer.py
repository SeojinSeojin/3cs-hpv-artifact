#!/usr/bin/env python3
"""
cot_scorer.py — the arm that was missing: let the model REASON, and show it
worked examples first.

WHAT WAS WRONG BEFORE
---------------------
LLMScorer ran zero-shot with reasoning explicitly suppressed
(enable_thinking=False, and the gpt-oss `final` channel forced). That was an
engineering convenience: one forward pass, deterministic, and a clean P(Yes)
for ranking. The cost was never stated - the model was denied the one thing
generative models are good at, so any conclusion about a ceiling drawn from
those numbers was drawn from a handicapped arm.

WHAT THIS DOES INSTEAD
----------------------
1. FEW-SHOT. k worked examples per axis, each showing a short rationale that
   ends in a verdict. Exemplars are drawn from a held-out pool that is
   REMOVED from evaluation, so nothing leaks.

2. REASONING. The model generates its rationale freely, up to a token budget.

3. LOGIT ANSWER EXTRACTION. Rather than parsing the generated text - which
   fails on hedging, refusals and formatting drift - the rationale is
   followed by a forced "Answer:" and the next-token distribution is read for
   Yes vs No. So the reasoning is real, and the answer is still a calibrated
   probability suitable for AUC and threshold tuning.

RATIONALES
----------
The exemplar rationales are not hand-written prose about specific posts.
They are built from the 3Cs facets: the rationale names which facet the post
engages and concludes from it. That keeps the reasoning tied to the codebook
rather than to one annotator's intuition, and it makes the few-shot arm a
third way of using the same decomposition - as an explanation template rather
than as OR conditions.
"""
import numpy as np

from hesitancy_prompts import FACETS, DEFINITION_Q, CS
from csv_io import read_csv_any
from run_hesitancy import HESITANCY_POLE

COT_SYSTEM = (
    "You are a careful annotator labelling Reddit posts for a public-health "
    "study of HPV vaccine hesitancy, following the WHO/SAGE 3Cs framework. "
    "For each post you reason briefly about what the post actually says, then "
    "give a one-word verdict. Judge only what the post states or clearly "
    "implies. Do not speculate about the author beyond the text."
)


def _rationale(c, positive, facet=None):
    """A short worked rationale in the shape we want the model to imitate."""
    if positive:
        f = facet or FACETS[c][0]
        return (f"The post raises {f['name'].replace('_', ' ')}, which is one "
                f"of the {c} concerns in the 3Cs framework. That is enough to "
                f"count as {c} hesitancy.")
    names = ", ".join(f["name"].replace("_", " ") for f in FACETS[c][:3])
    return (f"The post does not raise any of the {c} concerns ({names}, and "
            f"the others). Nothing here indicates {c} hesitancy.")


def load_exemplars(path, c, source_rows, texts, max_chars=900):
    """Build the few-shot block from an expert-written worksheet.

    Returns (positions_to_hold_out, rendered_block). Rows are matched by
    source_row, so the file itself defines the holdout and selection cannot
    drift from exclusion. Rows with an empty rationale are skipped with a
    warning rather than silently padded with a generated one - a fabricated
    rationale sitting among expert ones would quietly undo the point.
    """
    import hashlib
    import pandas as pd
    d = read_csv_any(path)
    d = d[d["axis"] == c]
    # The worksheet is edited by hand, so accept either the exported column
    # name or the one the annotators actually use, and either label encoding.
    if "label" in d.columns and "gold" not in d.columns:
        d = d.rename(columns={"label": "gold"})
    if "gold_verdict" in d.columns and "gold" not in d.columns:
        d["gold"] = (d["gold_verdict"].astype(str).str.strip().str.lower()
                     == "yes").astype(int)

    def _sha(t):
        return hashlib.sha1(str(t)[:2000].encode("utf-8")).hexdigest()[:12]
    d["rationale"] = d["rationale"].fillna("").astype(str)
    pos_of = {int(sr): i for i, sr in enumerate(source_rows)}

    keep_pos, blocks, missing, unfilled = [], [], 0, 0
    mismatched = []
    for _, r in d.iterrows():
        sr = int(r["source_row"])
        if sr not in pos_of:
            missing += 1
            continue
        i = pos_of[sr]
        # source_row is positional in the gold CSV, so verify the row still
        # holds the post the rationale was written for.
        if "post_sha" in d.columns and str(r.get("post_sha", "")):
            if _sha(texts[i]) != str(r["post_sha"]):
                mismatched.append(sr)
                continue
        keep_pos.append(i)
        rat = r["rationale"].strip()
        if not rat:
            unfilled += 1
            continue
        # The sheet's label is the RAW AXIS VALUE (+1/-1), the same encoding
        # as the gold CSV — that is how the annotator reads and fills it
        # ("it is Convenience=+1 because the child overcame the barrier").
        # Which raw value means hesitant differs per axis, so compare against
        # the axis's pole.
        #
        # This line used to test `== 1`. For complacency (pole +1) that is the
        # same thing, which is why complacency looked fine. For confidence and
        # convenience (pole -1) it inverted every exemplar: a post the
        # annotator explained as "shows trust in the vaccine" was rendered as
        # "Answer: Yes" to "does the post express LOW trust?", teaching the
        # model to call pro-vaccine posts hesitant. M3 confidence results
        # produced before this fix are invalid.
        pole = HESITANCY_POLE[c]
        verdict = "Yes" if int(float(r["gold"])) == pole else "No"
        blocks.append(
            f'Post:\n"""\n{str(texts[i])[:max_chars]}\n"""\n\n'
            f"Reasoning: {rat}\n"
            f"Answer: {verdict}")
    if missing:
        print(f"    WARNING: {missing} exemplar rows for {c} not found in the "
              f"evaluation set (different CSV or filtering?)")
    if mismatched:
        print(f"    ERROR: {len(mismatched)} exemplar row(s) for {c} point at "
              f"a DIFFERENT post than the rationale was written for "
              f"(source_row {mismatched[:5]}). The gold CSV has changed since "
              f"the worksheet was exported. Those rows were dropped — "
              f"re-export with ./run.sh exemplars and rewrite them.")
    if unfilled:
        print(f"    WARNING: {unfilled} exemplar(s) for {c} have no rationale "
              f"and were left out of the prompt, though still held out of "
              f"evaluation")
    print(f"    {len(blocks)} expert rationales in the {c} prompt")
    return np.array(keep_pos, dtype=int), "\n\n---\n\n".join(blocks)


def build_exemplars(texts, y, c, k=4, seed=42, max_chars=600):
    """Pick k balanced exemplars and return (indices, rendered block).

    The returned indices MUST be excluded from evaluation by the caller.
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = min(len(pos), max(1, k // 2))
    n_neg = min(len(neg), k - n_pos)
    if len(pos) and n_pos:
        pos = rng.choice(pos, n_pos, replace=False)
    else:
        pos = np.array([], dtype=int)
    if len(neg) and n_neg:
        neg = rng.choice(neg, n_neg, replace=False)
    else:
        neg = np.array([], dtype=int)
    idx = np.concatenate([pos, neg])
    rng.shuffle(idx)

    blocks = []
    for i in idx:
        verdict = "Yes" if y[i] == 1 else "No"
        blocks.append(
            f'Post:\n"""\n{str(texts[i])[:max_chars]}\n"""\n\n'
            f"Reasoning: {_rationale(c, y[i] == 1)}\n"
            f"Answer: {verdict}")
    return idx, "\n\n---\n\n".join(blocks)


class CoTScorer:
    """Few-shot + reasoning + logit answer extraction.

    Unlike LLMScorer this needs TWO passes per item: one to generate the
    rationale, one to read the answer distribution after it. That is roughly
    an order of magnitude slower, so use it on the M1_definition and M3_rubric
    arms (1 condition per axis) rather than on M2's 4-7 conditions.
    """

    def __init__(self, model_id, batch_size=4, dtype="bfloat16",
                 load_4bit=False, max_new_tokens=160, think=None):
        import torch
        from models import spec, infer_think, load_lm
        self.torch = torch
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.spec = spec(model_id)
        self.think = think or (self.spec["think"] if self.spec["think"] != "auto"
                               else infer_think(model_id))
        self.tok, self.model = load_lm(model_id, dtype=dtype,
                                       load_4bit=load_4bit)
        self.yes_ids = self._ids(["Yes", " Yes", "YES", "yes", " yes"])
        self.no_ids = self._ids(["No", " No", "NO", "no", " no"])
        self.exemplars = ""
        self.cache_tag = (f"cot:pv2{':prefill' if self.think == 'qwen' else ''}"
                          f":think={self.think}:mnt={max_new_tokens}")
        print(f"  [{model_id}] CoT scorer, reasoning ENABLED, "
              f"max_new_tokens={max_new_tokens}")

    def _ids(self, words):
        out = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if t:
                out.add(t[0])
        return sorted(out)

    def set_exemplars(self, block, axis):
        """Install the few-shot block for the axis currently being scored.

        The block's CONTENT is hashed into the cache tag, not just its shot
        count. Without that, editing a rationale in exemplars.csv and
        re-running replays the scores produced under the old rationales —
        silently, and the comparison you then write up is between two
        prompts, only one of which was ever run.
        """
        import hashlib
        self.exemplars = block
        h = hashlib.md5(block.encode("utf-8")).hexdigest()[:10]
        # pv = prompt layout version. Bump whenever _prompt's structure
        # changes: the exemplar hash only covers the block's content, not
        # where the question sits relative to it. pv2 = question moved ahead
        # of the examples; pv1 scores are invalid and must never be reused.
        nt = ":prefill" if self.think == "qwen" else ""
        self.cache_tag = (f"cot:pv2{nt}:think={self.think}:mnt={self.max_new_tokens}"
                          f":shots={block.count('Answer:')}:{axis}:ex={h}")

    def _prompt(self, post, question):
        # The question goes FIRST, then the worked examples, then the real
        # post. It used to go last -- after the examples -- which meant every
        # exemplar was a bare Post/Reasoning/Answer triple with nothing
        # stating what question the reasoning was answering. The model had
        # no criterion to bind the four demonstrations to, so it pattern-
        # matched on surface cues (topic overlap, which verdict came last)
        # instead of the actual judgement, and collapsed to predicting one
        # class for nearly every post regardless of content -- confirmed by
        # a probe post whose OWN generated reasoning said "expresses a
        # positive view... does not imply distrust" and then answered "Yes"
        # anyway. Putting the question first means all four examples, and
        # the real post, are read as instances of answering the SAME stated
        # question, which is what actually anchors reasoning to verdict.
        user = f"{question}\n\n"
        if self.exemplars:
            user += ("Here are worked examples of that judgement:\n\n"
                     f"{self.exemplars}\n\n---\n\n"
                     "Now the post to judge:\n")
        else:
            user += "Now the post to judge:\n"
        user += (f'"""\n{post}\n"""\n\n'
                 "Reason briefly, then finish with a line "
                 "'Answer: Yes' or 'Answer: No'.")
        msgs = [{"role": "system", "content": COT_SYSTEM},
                {"role": "user", "content": user}]
        # Reasoning is WANTED here, so no thinking suppression - except for
        # harmony, where the analysis channel is not returned to us and would
        # swallow the rationale.
        # Qwen3.5 thinks by default: given 160 tokens it spends them all on a
        # "Thinking Process: 1. Analyze the Request..." preamble and never
        # reaches a judgement, so the forced answer is read off boilerplate
        # that does not depend on the post (R=1.000 on every axis). The
        # prompt already asks for brief reasoning in the visible reply, so
        # native thinking is switched off and the model writes that instead.
        kw = {}
        if self.think == "qwen":
            kw["enable_thinking"] = False
        try:
            s = self.tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True, **kw)
        except TypeError:
            s = self.tok.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)
        # Qwen3.5 opens every reply with a "Thinking Process: 1. Analyze the
        # Request: ..." restatement of the task and never reaches a judgement
        # inside any sane token budget -- at 400 and 700 tokens it was still
        # in the preamble, arguing with itself about what the 3Cs stand for.
        # enable_thinking=False does not touch it, because this is a trained
        # output habit, not the native <think> channel. Prefilling the reply
        # with "Reasoning:" leaves no room to open that block: the model has
        # to continue a sentence that is already judging the post.
        if self.think == "qwen":
            s = s + "Reasoning:"
        if self.think == "harmony" and "<|channel|>" not in \
                s.split("<|start|>assistant")[-1]:
            s += "<|channel|>final<|message|>"
        return s

    def score(self, pairs):
        torch = self.torch
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            prompts = [self._prompt(p, q) for p, q in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=6144).to(
                               self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc, max_new_tokens=self.max_new_tokens,
                    do_sample=False, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            rationales = self.tok.batch_decode(new, skip_special_tokens=True)

            # Second pass: force the answer slot and read Yes/No.
            forced = []
            for pr, r in zip(prompts, rationales):
                r = r.split("Answer:")[0].strip()
                forced.append(f"{pr}{r}\nAnswer:")
            enc2 = self.tok(forced, return_tensors="pt", padding=True,
                            truncation=True, max_length=6144).to(
                                self.model.device)
            with torch.no_grad():
                logits = self.model(**enc2).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            py = probs[:, self.yes_ids].sum(dim=-1)
            pn = probs[:, self.no_ids].sum(dim=-1)
            mass = (py + pn).cpu().numpy()
            frac = (py / (py + pn).clamp_min(1e-9)).cpu().numpy()
            for v, m, r in zip(frac, mass, rationales):
                out.append({"fires": bool(v > 0.5), "p": float(v),
                            "answer_mass": float(m),
                            "rationale": r.strip()[:400]})
        return out