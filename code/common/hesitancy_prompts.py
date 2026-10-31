#!/usr/bin/env python3
"""
hesitancy_prompts.py — prompt inventory for post-level HPV vaccine-hesitancy
detection under the WHO/SAGE 3Cs model.

TASK
----
Binary, POST level:   hesitant = 1  /  not hesitant = 0
This is deliberately different from the per-axis +1/-1 task in
prompt_ablation_v5_1.py. Here the 3Cs are *evidence sources* for a single
post-level decision, not three separate labels.

METHODS COMPARED
----------------
M1_naive
    The undecomposed control, three short hypotheses (one per C), reused
    verbatim from the L1_minimal family of prompt_ablation_v5_1.py so results
    stay comparable with the earlier per-axis experiments.
    Decision:  hesitant  <=>  ANY of the 3 conditions fires.

M1_definition
    IMPORTANT CONTROL, not in the original request but needed to make the
    comparison interpretable. Still three conditions (one per C), but each one
    carries the full SAGE construct definition in a single sentence.
    Without this arm, a win for M2 is ambiguous: it could come from
    decomposition, or merely from M2 having more definitional content in the
    prompt. M1_definition holds content roughly constant and varies only
    decomposition.
    Decision:  hesitant  <=>  ANY of the 3 conditions fires.

M2_facets
    The decomposed method. Each C is split into the sub-conditions the source
    text enumerates; every sub-condition is tested independently.
    Decision:  hesitant  <=>  ANY facet of ANY C fires  (two-level OR).

CONFOUND TO KEEP IN MIND
------------------------
M2 has 15 chances to fire and M1 has 3. Under an OR rule that mechanically
raises recall and lowers precision regardless of prompt quality. The runner
therefore reports precision/recall separately, per-facet firing rates, and a
leave-one-facet-out ablation, so a recall-only "win" is visible as such.

SOURCE
------
MacDonald NE, SAGE Working Group on Vaccine Hesitancy. "Vaccine hesitancy:
Definition, scope and determinants." Vaccine 33 (2015) 4161-4164. CC BY.
The `source` field on each facet records which clause of the paper's Section 5
the facet operationalises. The facet wording itself is an operational codebook
for this Reddit annotation task, not text quoted from the paper.
"""

CS = ["confidence", "complacency", "convenience"]


# Aspect glosses used by the `absa` mode to bind a hypothesis to the right
# construct. Source-faithful summaries of MacDonald et al. Section 5.
ASPECT = {
    "confidence": (
        "trust in the safety and effectiveness of the HPV vaccine, in the "
        "reliability and competence of the health services and professionals "
        "that deliver it, and in the motivations of the policy-makers who "
        "decide it is needed"
    ),
    "complacency": (
        "whether the risk of HPV infection or HPV-related cancer is perceived "
        "as low and HPV vaccination is therefore not seen as a necessary "
        "preventive action"
    ),
    "convenience": (
        "physical availability, affordability and willingness to pay, "
        "geographical accessibility, understandability given language and "
        "health literacy, the appeal and real or perceived quality of the "
        "immunization service, and whether it is offered at a time, place and "
        "cultural context that is convenient and comfortable"
    ),
}

# Full-construct definitions, used by the M1_definition control arm.
DEFINITION = {
    "confidence": (
        "This post expresses low trust in the HPV vaccine's safety or "
        "effectiveness, in the health services or professionals that deliver "
        "it, or in the motivations of the policy-makers or companies behind it."
    ),
    "complacency": (
        "This post treats the risk of HPV infection or HPV-related cancer as "
        "low, or treats HPV vaccination as not a necessary preventive action."
    ),
    "convenience": (
        "This post describes the HPV vaccine as hard to obtain, whether "
        "because of availability, cost, distance, confusing information, or an "
        "inconvenient or uncomfortable service."
    ),
}

DEFINITION_Q = {
    "confidence": (
        "Does the post express low trust in the HPV vaccine's safety or "
        "effectiveness, in the health services or professionals that deliver "
        "it, or in the motivations of the policy-makers or companies behind it?"
    ),
    "complacency": (
        "Does the post treat the risk of HPV infection or HPV-related cancer "
        "as low, or treat HPV vaccination as not a necessary preventive action?"
    ),
    "convenience": (
        "Does the post describe the HPV vaccine as hard to obtain, whether "
        "because of availability, cost, distance, confusing information, or an "
        "inconvenient or uncomfortable service?"
    ),
}

# --------------------------------------------------------------------------
# M1_naive — verbatim from prompt_ablation_v5_1.py, FAMILIES["L1_minimal"],
# taking the hesitancy pole of each axis (HESITANCY_POLE = conf -1,
# comp +1, conv -1).
# --------------------------------------------------------------------------
M1_NAIVE = {
    "confidence": {
        "nli": "This post is negative about the HPV vaccine.",
        "llm": "Is this post negative about the HPV vaccine?",
    },
    "complacency": {
        "nli": "This post says the HPV vaccine is not needed.",
        "llm": "Does this post say the HPV vaccine is not needed?",
    },
    "convenience": {
        "nli": "Getting the HPV vaccine was hard.",
        "llm": "Does this post say getting the HPV vaccine was hard?",
    },
}

# --------------------------------------------------------------------------
# M2_facets — decomposition of each C into the sub-conditions enumerated in
# MacDonald et al. Section 5.
# --------------------------------------------------------------------------
FACETS = {
    "confidence": [
        dict(
            id="CONF.1", name="vaccine_safety",
            source="confidence (i): trust in the safety of vaccines",
            nli="This post says the HPV vaccine is unsafe or causes harm.",
            llm="Does the post say or imply the HPV vaccine is unsafe, risky, "
                "or causes harmful side effects?",
        ),
        dict(
            id="CONF.2", name="vaccine_effectiveness",
            source="confidence (i): trust in the effectiveness of vaccines",
            nli="This post says the HPV vaccine does not work or is ineffective.",
            llm="Does the post say or imply the HPV vaccine does not work, or "
                "that its protection is weak or short-lived?",
        ),
        dict(
            id="CONF.3", name="delivery_system_trust",
            source="confidence (ii): trust in the delivering system, including "
                   "reliability and competence of health services and professionals",
            nli="This post expresses distrust in the doctors, clinics, or health "
                "services that give the HPV vaccine.",
            llm="Does the post express distrust in, or describe incompetence or "
                "unreliability of, the doctors, clinics, or health services "
                "that deliver the HPV vaccine?",
        ),
        dict(
            id="CONF.4", name="policymaker_motive_trust",
            source="confidence (iii): trust in the motivations of policy-makers "
                   "who decide on needed vaccines",
            nli="This post expresses distrust in the motives of the governments, "
                "regulators, or pharmaceutical companies behind the HPV vaccine.",
            llm="Does the post question the motives of governments, regulators, "
                "public-health authorities, or pharmaceutical companies "
                "regarding the HPV vaccine?",
        ),
    ],
    "complacency": [
        dict(
            id="COMP.1", name="low_perceived_disease_risk",
            source="complacency: perceived risks of vaccine-preventable disease are low",
            nli="This post says the risk of HPV infection or HPV-related cancer "
                "is low or not a concern.",
            llm="Does the post treat the risk of catching HPV, or of "
                "HPV-related cancer, as low, unlikely, or not a concern?",
        ),
        dict(
            id="COMP.2", name="vaccination_not_necessary",
            source="complacency: vaccination is not deemed a necessary "
                   "preventive action",
            nli="This post says HPV vaccination is not a necessary precaution.",
            llm="Does the post treat HPV vaccination as unnecessary, optional, "
                "pointless, or not worth taking?",
        ),
        dict(
            id="COMP.3", name="competing_priorities",
            source="complacency: other life or health responsibilities seen as "
                   "more important at that point in time",
            nli="This post treats other life or health concerns as more "
                "important than getting the HPV vaccine.",
            llm="Does the post indicate that other life or health "
                "responsibilities are more pressing than getting the HPV "
                "vaccine, so it is postponed or deprioritised?",
        ),
        dict(
            id="COMP.4", name="low_self_efficacy",
            source="complacency: self-efficacy, the perceived or real ability "
                   "to take action to be vaccinated",
            nli="This post says the author cannot manage to get the HPV vaccine "
                "or has not got around to it.",
            llm="Does the post indicate the author does not feel able to take "
                "the steps to get vaccinated, or has simply never got around "
                "to it?",
        ),
    ],
    "convenience": [
        dict(
            id="CONV.1", name="physical_availability",
            source="convenience: physical availability",
            nli="This post says the HPV vaccine was unavailable, out of stock, "
                "or could not be booked.",
            llm="Does the post say the HPV vaccine was unavailable, out of "
                "stock, fully booked, or otherwise could not be obtained?",
        ),
        dict(
            id="CONV.2", name="affordability_willingness_to_pay",
            source="convenience: affordability and willingness-to-pay",
            nli="This post says the HPV vaccine was too expensive or not covered "
                "by insurance.",
            llm="Does the post raise cost as a barrier, including price, lack "
                "of insurance coverage, or unwillingness to pay for the HPV "
                "vaccine?",
        ),
        dict(
            id="CONV.3", name="geographical_accessibility",
            source="convenience: geographical accessibility",
            nli="This post says an HPV vaccination site was too far away or hard "
                "to travel to.",
            llm="Does the post describe distance, travel, or transport as a "
                "barrier to getting the HPV vaccine?",
        ),
        dict(
            id="CONV.4", name="comprehension_health_literacy",
            source="convenience: ability to understand, language and health literacy",
            nli="This post says the information about the HPV vaccine was "
                "confusing or hard to understand.",
            llm="Does the post describe the information, instructions, or "
                "eligibility rules about the HPV vaccine as confusing, "
                "contradictory, or hard to understand?",
        ),
        dict(
            id="CONV.5", name="service_appeal",
            source="convenience: appeal of immunization services",
            nli="This post says the HPV vaccination service was unappealing or "
                "off-putting.",
            llm="Does the post describe the vaccination setting or the way the "
                "service is offered as unappealing, unwelcoming, or "
                "off-putting?",
        ),
        dict(
            id="CONV.6", name="service_quality",
            source="convenience: real or perceived quality of the service",
            nli="This post says the HPV vaccination service was poor quality, "
                "disorganised, or badly run.",
            llm="Does the post describe the HPV vaccination service as poor "
                "quality, disorganised, rushed, badly run, or a bad "
                "experience with staff?",
        ),
        dict(
            id="CONV.7", name="time_place_cultural_context",
            source="convenience: delivered at a time, place and cultural context "
                   "that is convenient and comfortable",
            nli="This post says the time, place, or setting of HPV vaccination "
                "was inconvenient or uncomfortable.",
            llm="Does the post say the appointment time, location, or cultural "
                "or social setting of HPV vaccination was inconvenient, "
                "uncomfortable, or embarrassing?",
        ),
    ],
}


# --------------------------------------------------------------------------
# M3_rubric — the facets used as a REASONING RUBRIC rather than as separate
# queries.
#
# M2 asks each facet independently and ORs the answers, so the model never
# sees the facets together and never weighs them against each other. M3 puts
# the same facet list into ONE prompt as a checklist, lets the model reason
# over it in natural language, and then extracts a single answer.
#
# Same information, three different ways of using it:
#     M1_definition  the construct stated once, no sub-structure
#     M2_facets      sub-structure as N independent yes/no probes, OR'd
#     M3_rubric      sub-structure as a checklist the model reasons over
#
# If decomposition helps at all, this is the arm most likely to show it: the
# OR in M2 destroys the weighing step, and M3 restores it.
# --------------------------------------------------------------------------
def rubric(c, mode="llm"):
    """One prompt per axis carrying the whole facet checklist."""
    items = "\n".join(f"  - {f['name'].replace('_', ' ')}: {f['llm']}"
                       for f in FACETS[c])
    return (
        f"Definition. {DEFINITION_Q[c]}\n\n"
        f"Consider each of these specific aspects of {c} in turn:\n"
        f"{items}\n\n"
        f"Think briefly about which, if any, of these the post actually "
        f"raises. Do not infer beyond what the post says. Then give your "
        f"verdict."
    )


def _absa(text, c, question=False):
    """Bind a condition to its 3Cs aspect for the `absa` scoring mode."""
    a = ASPECT[c]
    if question:
        low = text[0].lower() + text[1:]
        return f"With respect to {a}: {low}"
    if text.startswith("This post "):
        core = "the post " + text[len("This post "):]
    else:
        core = text[0].lower() + text[1:]
    return f"With respect to {a}, {core}"


def conditions(method, mode, c):
    """Conditions for ONE 3Cs axis's classifier.

    The task is THREE independent binary classifiers, one per C. There is no
    step that combines the three axes — each is its own label, scored on its
    own annotated subset.

        M1_naive       1 condition   short phrasing of this C
        M1_definition  1 condition   this C's SAGE definition
        M2_facets      N conditions  this C's facets, combined with OR

    So OR exists only inside M2_facets, and only over the facets of a single
    C: 4 for confidence, 4 for complacency, 7 for convenience. M1 arms are
    genuinely single-prompt, and their decision needs no aggregation at all.

    method : M1_naive | M1_definition | M2_facets
    mode   : nli | absa | llm
    c      : confidence | complacency | convenience
    """
    if mode not in ("nli", "absa", "llm"):
        raise ValueError(f"unknown mode {mode!r}")
    if c not in CS:
        raise ValueError(f"unknown axis {c!r}")
    q = mode == "llm"
    key = "llm" if q else "nli"

    if method == "M1_naive":
        t = M1_NAIVE[c][key]
        return [dict(id=f"M1.{c[:4].upper()}", c=c, name=f"naive_{c}",
                     text=_absa(t, c, q) if mode == "absa" else t,
                     source="single-prompt control (L1_minimal)")]

    if method == "M1_definition":
        t = DEFINITION_Q[c] if q else DEFINITION[c]
        return [dict(id=f"M1D.{c[:4].upper()}", c=c, name=f"definition_{c}",
                     text=_absa(t, c, q) if mode == "absa" else t,
                     source="single-prompt carrying this C's SAGE definition")]

    if method == "M3_rubric":
        return [dict(id=f"M3.{c[:4].upper()}", c=c, name=f"rubric_{c}",
                     text=rubric(c, mode),
                     source="all facets of this C as a reasoning checklist "
                            "in one prompt")]

    if method == "M2_facets":
        out = []
        for f in FACETS[c]:
            t = f[key]
            out.append(dict(id=f["id"], c=c, name=f["name"],
                            text=_absa(t, c, q) if mode == "absa" else t,
                            source=f["source"]))
        return out

    raise ValueError(f"unknown method {method!r}")


METHODS = ["M1_naive", "M1_definition", "M2_facets", "M3_rubric"]

# M3 only makes sense for a generative model that can reason in text.
LLM_ONLY_METHODS = {"M3_rubric"}
MODES = ["nli", "absa", "llm"]


def _selfcheck():
    for m in METHODS:
        for md in MODES:
            for c in CS:
                cs = conditions(m, md, c)
                assert cs, (m, md, c)
                assert all(x["c"] == c for x in cs)
                ids = [x["id"] for x in cs]
                assert len(ids) == len(set(ids)), f"dup id in {m}/{md}/{c}"
    for c in CS:
        assert len(conditions("M3_rubric", "llm", c)) == 1
        assert len(conditions("M1_naive", "nli", c)) == 1
        assert len(conditions("M1_definition", "nli", c)) == 1
        assert len(conditions("M2_facets", "nli", c)) == len(FACETS[c])
    assert [len(FACETS[c]) for c in CS] == [4, 4, 7]


_selfcheck()


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "nli"
    bar = "=" * 70
    for c in CS:
        print(bar)
        print(c.upper() + " classifier  (" + mode + ")")
        print(bar)
        for m in METHODS:
            cs = conditions(m, mode, c)
            rule = "OR over facets" if len(cs) > 1 else "single condition"
            print("  --- {} ({} cond, {}) ---".format(m, len(cs), rule))
            for x in cs:
                print("    [{:<8}] {}".format(x["id"], x["text"]))
            print("")
