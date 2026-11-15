#!/usr/bin/env python3
"""
comp_v2_prompts.py - the two revised COMPLACENCY prompts for the sensitivity
analysis. New methods only; hesitancy_prompts.py is not touched.

    M1_comp_v2   one question. score = P(Yes)
    M2_comp_v2   two questions, each asked separately.
                 score = min(P(A = Yes), 1 - P(B = Yes))

The question text below is verbatim from the analysis plan. The system prompt,
the user wrapper and the 3,000-character truncation are imported from the main
pipeline (run_hesitancy.py), so only the question differs from M1_definition.

prompt_record() / prompt_sha256() fix exactly what was sent to the models.
The test-set stage writes both next to its results.
"""
import hashlib
import json

import numpy as np

from run_hesitancy import LLM_SYSTEM, LLM_USER, MAX_CHARS, SCORER_VERSION

AXIS = "complacency"

M1_COMP_V2_Q = (
    "Does the post treat HPV vaccination as unnecessary or not worth getting, "
    "stated directly or implied, because HPV or HPV-related cancer is not seen "
    "as a threat (for example, low risk, not sexually active, the infection "
    "clears on its own, or screening is enough)? Answer No if the only reason "
    "given is distrust of the vaccine's safety or effectiveness, or cost or "
    "access."
)

M2_COMP_V2_A = (
    "Does the post treat HPV vaccination as unnecessary, optional, or not "
    "worth getting, whether stated directly, implied, or suggested indirectly?"
)

M2_COMP_V2_B = (
    "Is the only reason the post gives for not needing HPV vaccination distrust "
    "of the vaccine's safety or effectiveness, or its cost or access? (Answer "
    "No if the post gives no reason, or if it gives any other reason, such as "
    "low risk of HPV or HPV-related cancer.)"
)

# condition id -> question. Each condition is one forward pass per entry.
CONDITIONS = {
    "M1V2.COMP": M1_COMP_V2_Q,
    "M2V2.A": M2_COMP_V2_A,
    "M2V2.B": M2_COMP_V2_B,
}

METHODS = {
    "M1_comp_v2": dict(conditions=["M1V2.COMP"],
                       rule="score = P(M1V2.COMP = Yes)"),
    "M2_comp_v2": dict(conditions=["M2V2.A", "M2V2.B"],
                       rule="score = min(P(M2V2.A = Yes), 1 - P(M2V2.B = Yes))"),
}
METHOD_NAMES = list(METHODS)


def combine(method, p):
    """p: {condition_id: array of P(Yes)} -> array of method scores."""
    if method == "M1_comp_v2":
        return np.asarray(p["M1V2.COMP"], dtype=float)
    if method == "M2_comp_v2":
        a = np.asarray(p["M2V2.A"], dtype=float)
        b = np.asarray(p["M2V2.B"], dtype=float)
        return np.minimum(a, 1.0 - b)
    raise ValueError(method)


def cond_sha(cid):
    """Short hash of one condition's full prompt (question + wrapper +
    truncation + scorer version). Stored with every score, so a score is
    only reused for the exact prompt that produced it."""
    raw = json.dumps([SCORER_VERSION, MAX_CHARS, LLM_SYSTEM, LLM_USER,
                      CONDITIONS[cid]])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def prompt_record():
    return dict(
        axis=AXIS,
        system_prompt=LLM_SYSTEM,
        user_wrapper=LLM_USER,
        max_chars=MAX_CHARS,
        scorer_version=SCORER_VERSION,
        readout="next-token P(Yes) vs P(No), renormalised over the two "
                "(run_hesitancy.LLMScorer)",
        conditions=CONDITIONS,
        methods=METHODS,
    )


def prompt_sha256():
    raw = json.dumps(prompt_record(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


if __name__ == "__main__":
    print(json.dumps(prompt_record(), indent=2, ensure_ascii=False))
    print("sha256:", prompt_sha256())
