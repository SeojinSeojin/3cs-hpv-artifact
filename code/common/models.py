#!/usr/bin/env python3
"""
models.py — model registry for the hesitancy experiment.

WHY A REGISTRY AND NOT A LIST OF STRINGS
----------------------------------------
Two things break a hardcoded model list:

1. Repo IDs churn and several families are gated (Gemma, Llama). A run that
   dies 40 minutes in because repo #4 needs a licence click is a wasted
   evening, so `check_models()` verifies every repo up front.

2. Answer readout is family-specific. The LLM backend reads the next-token
   distribution at the position where the answer belongs. Where that position
   is depends on the chat template:
     - Qwen3.x thinks by default            -> enable_thinking=False
     - gpt-oss uses the harmony format and  -> force the `final` channel
       opens an `analysis` channel first
     - Gemma/Llama/Mistral answer directly  -> no forcing needed
   Getting this wrong does not crash. It silently reads the distribution at a
   position where "Yes"/"No" carry almost no mass, and you get noise that
   looks like a model result. That is what `answer_mass` in the output is for.

CHOOSING MODELS FOR *THIS* EXPERIMENT
-------------------------------------
The claim under test is about prompt structure (facet decomposition), not
about any one model. So the thing that matters is LINEAGE DIVERSITY, not peak
benchmark score. A result that holds on Qwen alone is a Qwen artifact; the
same result across four independently pretrained families is a finding.

That is why the default sweep spans four different labs at moderate size
rather than one frontier model. Spend GPU hours on breadth here, not depth.
"""

# tier: what it takes to run
#   small  ~16 GB VRAM
#   mid    ~24-48 GB
#   large  80 GB+, or heavy quantisation
#
# think: how to force the answer position
#   none      first generated token is the answer
#   qwen      pass enable_thinking=False to the chat template
#   harmony   append the gpt-oss final-channel header
#   gemma     configurable thinking; template flag if present, else prefill
#
# verified: the repo ID was confirmed against a current model card. Unverified
#   entries are best-effort and are exactly why you should run --check-models.

# tier: what it takes to run
#   small  ~16 GB VRAM
#   mid    ~24-48 GB
#   large  80 GB+, or heavy quantisation
#
# think: how to force the answer position
#   none      first generated token is the answer
#   qwen      pass enable_thinking=False to the chat template
#   harmony   append the gpt-oss final-channel header
#   gemma     configurable thinking; template flag if present, else prefill
#
# arch: which Auto* class loads it
#   causal    AutoModelForCausalLM
#   itt       AutoModelForImageTextToText (unified VL checkpoints — Gemma 4
#             and Qwen3.5 are BOTH of these, even for pure-text use. Loading
#             them with AutoModelForCausalLM raises, which is what killed
#             three of the four models in the last sweep.)
#
# min_tf: minimum transformers version that registers the model_type.
#   gemma4  -> 5.5.0   (model_type registered in transformers 5.5)
#   qwen3_5 -> 5.0     (added to transformers 2026-02-09)
#   Under that version the failure is NOT a clean "unsupported architecture":
#   the tokenizer crashes first with AttributeError: 'list' object has no
#   attribute 'keys', which reads like a corrupt download. Hence preflight().
#
# vram_bf16: measured checkpoint size, bf16, weights only. Add ~15% for
#   activations and KV at batch 4-8 with 4k context.
#
# prequant: checkpoint ships its own quantisation (gpt-oss is native MXFP4).
#   Passing dtype=bfloat16 DEQUANTISES it — 20B goes from ~13 GB to ~42 GB
#   and OOMs a 24 GB card. These must load with dtype="auto".

REGISTRY = {
    # ---------------------------------------------------------------- Alibaba
    "Qwen/Qwen3.5-4B": dict(
        lab="Alibaba", tier="small", think="qwen", verified=True,
        arch="itt", min_tf="5.0", vram_bf16=9,
        license="Apache-2.0", note="cheapest member of the family; use to "
                                   "check whether the M1/M2 gap is size-dependent"),
    "Qwen/Qwen3.5-9B": dict(
        lab="Alibaba", tier="mid", think="qwen", verified=True,
        arch="itt", min_tf="5.0", vram_bf16=19.3,
        license="Apache-2.0", note="default Qwen pick; 19.3GB bf16, fits a "
                                   "24GB card. Qwen3_5ForConditionalGeneration"),
    "Qwen/Qwen3.5-27B": dict(
        lab="Alibaba", tier="large", think="qwen", verified=True,
        arch="itt", min_tf="5.0", vram_bf16=55,
        license="Apache-2.0", note="use --load-4bit below 80GB"),
    "Qwen/Qwen3.8-27B": dict(
        lab="Alibaba", tier="large", think="qwen", verified=False,
        arch="itt", min_tf="5.0", vram_bf16=55.6,
        license="Apache-2.0", note="UNVERIFIED repo id — run ./run.sh check"),

    # ------------------------------------------------------------------ OpenAI
    "openai/gpt-oss-20b": dict(
        lab="OpenAI", tier="small", think="harmony", verified=True,
        arch="causal", min_tf="4.55", vram_bf16=13, prequant=True,
        license="Apache-2.0",
        note="21B MoE, 3.6B active, native MXFP4 ~13GB. MUST load with "
             "dtype='auto': forcing bf16 dequantises to ~42GB and OOMs"),
    "openai/gpt-oss-120b": dict(
        lab="OpenAI", tier="large", think="harmony", verified=True,
        arch="causal", min_tf="4.55", vram_bf16=65, prequant=True,
        license="Apache-2.0", note="single H100 in MXFP4"),

    # ------------------------------------------------------------------ Google
    # Repo IDs are CASE-SENSITIVE on the Hub and the Gemma 4 sizes are
    # capitalised: E2B, E4B, 12B, 26B-A4B, 31B. The lowercase IDs used in the
    # previous sweep ("gemma-4-26b-a4b-it") 404 — that is not a gating failure.
    # Gemma 4 is Apache-2.0, so no licence click, unlike Gemma 3.
    "google/gemma-4-E4B-it": dict(
        lab="Google", tier="small", think="gemma", verified=True, gated=False,
        arch="itt", min_tf="5.5.0", vram_bf16=9,
        license="Apache-2.0", note="'effective 4B' via per-layer embeddings; "
                                   "the Google entry that fits a 16GB card"),
    "google/gemma-4-12B-it": dict(
        lab="Google", tier="mid", think="gemma", verified=True, gated=False,
        arch="itt", min_tf="5.5.0", vram_bf16=24,
        license="Apache-2.0", note="dense 12B; ~24GB bf16 is too tight on a "
                                   "24GB card — use --load-4bit"),
    "google/gemma-4-26B-A4B-it": dict(
        lab="Google", tier="mid", think="gemma", verified=True, gated=False,
        arch="itt", min_tf="5.5.0", vram_bf16=51.6,
        license="Apache-2.0", note="MoE, 4B active but 51.6GB of weights — "
                                   "needs 4-bit or a 80GB card, NOT a 24GB one"),
    "google/gemma-4-31B-it": dict(
        lab="Google", tier="large", think="gemma", verified=True, gated=False,
        arch="itt", min_tf="5.5.0", vram_bf16=62,
        license="Apache-2.0", note="dense 31B"),
    "google/gemma-3-12b-it": dict(
        lab="Google", tier="mid", think="none", verified=True, gated=True,
        arch="causal", min_tf="4.50", vram_bf16=24,
        license="Gemma", note="previous generation; works on transformers 4.x, "
                              "so it is the Google fallback for the NLI venv"),

    # --------------------------------------------------------------- Microsoft
    "microsoft/Phi-4-mini-instruct": dict(
        lab="Microsoft", tier="small", think="none", verified=True,
        arch="causal", min_tf="4.49", vram_bf16=7.7,
        license="MIT", note="3.8B. The ONLY model that loaded last sweep — "
                            "because it is the only pre-transformers-5 one"),

    # ------------------------------------------------------------------ Mistral
    "mistralai/Mistral-Small-4-119B-2603": dict(
        lab="Mistral", tier="large", think="none", verified=False,
        arch="causal", min_tf="4.57", vram_bf16=238,
        license="Apache-2.0",
        note="UNVERIFIED repo id. Needs --load-4bit and mistral_common"),

    # -------------------------------------------------------------------- Meta
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": dict(
        lab="Meta", tier="mid", think="none", verified=False, gated=True,
        arch="itt", min_tf="4.51",
        license="Llama-4-Community",
        note="gated and the licence has usage caps; check before publishing"),
}

# ---------------------------------------------------------------- the sweeps
#
# Pick by VRAM, not by ambition. Four labs is the point; four labs you cannot
# load is worth less than three you can.

# One 16GB card. Three labs, no quantisation.
SMALL_SWEEP = [
    "microsoft/Phi-4-mini-instruct",   # 7.7
    "google/gemma-4-E4B-it",           # 9
    "Qwen/Qwen3.5-4B",                 # 9
    "openai/gpt-oss-20b",              # 13 MXFP4
]

# One 24GB card. Four labs. This is the set the paper should report.
DEFAULT_SWEEP = [
    "microsoft/Phi-4-mini-instruct",   # 7.7
    "google/gemma-4-E4B-it",           # 9
    "Qwen/Qwen3.5-9B",                 # 19.3
    "openai/gpt-oss-20b",              # 13 MXFP4
]

# 48GB+, or 24GB with --load-4bit. Run SECOND, as a size check on the finding.
LARGE_SWEEP = [
    "google/gemma-4-26B-A4B-it",
    "Qwen/Qwen3.5-27B",
    "openai/gpt-oss-120b",
]

SWEEPS = {"default": DEFAULT_SWEEP, "small": SMALL_SWEEP, "large": LARGE_SWEEP}

# Hugging Face commits for the four paper models. The original runs (Jul-Oct
# 2026) loaded `main`; for Phi, Qwen and gpt-oss `main` has not changed since
# before then. Gemma changed on 2026-07-15/20 and 2026-11-03: ee0ef602 is the
# last commit before the runs ended; the pre-July candidate is a4c2d58b.
# Override with HF_REVISIONS="repo=commit,repo=commit".
REVISIONS = {
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
    "google/gemma-4-E4B-it":         "ee0ef6023621cff504d758262d4e04895a5af4a2",
    "Qwen/Qwen3.5-9B":               "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "openai/gpt-oss-20b":            "6cee5e81ee83917806bbde320786a8fb61efebee",
}


def revision(model_id):
    """Pinned commit for a model (None = latest `main`)."""
    import os
    for pair in filter(None, os.environ.get("HF_REVISIONS", "").split(",")):
        repo, _, rev = pair.strip().partition("=")
        if repo == model_id:
            return rev
    return REVISIONS.get(model_id)


def spec(model_id):
    """Registry entry for a model, with safe defaults for unknown IDs."""
    d = dict(lab="unknown", tier="unknown", think="auto", verified=False,
             gated=False, license="unknown", note="")
    d.update(REGISTRY.get(model_id, {}))
    d["model_id"] = model_id
    return d


def infer_think(model_id):
    """Guess the answer-forcing mode for a model not in the registry."""
    m = model_id.lower()
    if "gpt-oss" in m:
        return "harmony"
    if "qwen3" in m or "qwq" in m:
        return "qwen"
    if "gemma-4" in m or "gemma4" in m:
        return "gemma"
    return "none"


def _ver_tuple(v):
    out = []
    for part in str(v).split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out + [0, 0])[:3]


def preflight(model_id):
    """Fail early and legibly if transformers is too old for this checkpoint.

    Without this the real failure surfaces as, for gemma4 on transformers 4.x:

        AttributeError: 'list' object has no attribute 'keys'

    raised inside the TOKENIZER, before any architecture check runs. That
    looks like a corrupt download and costs an evening.
    """
    s = spec(model_id)
    need = s.get("min_tf")
    if not need:
        return
    try:
        import transformers
        have = transformers.__version__
    except ImportError:
        return
    if _ver_tuple(have) < _ver_tuple(need):
        raise RuntimeError(
            f"{model_id} needs transformers >= {need}, this venv has {have}. "
            f"The <5.0 pin in requirements.txt exists to protect the DeBERTa "
            f"arm; run the LLM arm in the separate venv built from "
            f"requirements-llm.txt (./run.sh setup-llm).")


def load_lm(model_id, dtype="bfloat16", load_4bit=False, batch_padding=True):
    """Load tokenizer + model for a generative scorer. Returns (tok, model).

    Centralised because LLMScorer and CoTScorer had two copies of this, and
    both copies hardcoded AutoModelForCausalLM. Three of the four models in
    the default sweep are unified vision-language checkpoints whose text
    tower is only reachable through AutoModelForImageTextToText.
    """
    import torch
    from transformers import AutoTokenizer, AutoConfig

    preflight(model_id)
    s = spec(model_id)
    rev = revision(model_id)
    print(f"  [{model_id}] revision {rev or 'main (unpinned)'}")

    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if batch_padding:
        tok.padding_side = "left"

    kw = {"device_map": "auto", "revision": rev}
    prequant = bool(s.get("prequant"))
    if not prequant:
        try:
            cfg = AutoConfig.from_pretrained(model_id, revision=rev)
            prequant = getattr(cfg, "quantization_config", None) is not None
        except Exception:
            cfg = None
    if load_4bit:
        from transformers import BitsAndBytesConfig
        if prequant:
            raise RuntimeError(
                f"{model_id} ships its own quantisation; --load-4bit would "
                f"dequantise then requantise it. Drop the flag.")
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4")
    elif prequant:
        # Forcing a dtype on an MXFP4 checkpoint dequantises it.
        kw["dtype"] = "auto"
    else:
        kw["dtype"] = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    order = ["itt", "causal"] if s.get("arch") == "itt" else ["causal", "itt"]
    errs = []
    for which in order:
        try:
            if which == "causal":
                from transformers import AutoModelForCausalLM as Cls
            else:
                from transformers import AutoModelForImageTextToText as Cls
        except ImportError as e:
            errs.append(f"{which}: {e}")
            continue
        try:
            model = Cls.from_pretrained(model_id, **kw).eval()
            if which != s.get("arch"):
                print(f"  [{model_id}] loaded as {which} "
                      f"(registry says {s.get('arch')}) — update models.py")
            return tok, model
        except Exception as e:
            errs.append(f"{which}: {type(e).__name__}: {str(e)[:200]}")

    raise RuntimeError(f"could not load {model_id}\n    " + "\n    ".join(errs))


def check_models(model_ids, token=None):
    """Preflight: does each repo exist and can we read it?

    Returns a list of dicts. Run this before a long sweep. It costs a few
    seconds and catches the two failures that otherwise surface an hour in:
    a renamed repo, and a gated repo you have not accepted.
    """
    try:
        from huggingface_hub import model_info
        from huggingface_hub.utils import (
            RepositoryNotFoundError, GatedRepoError, HfHubHTTPError)
    except ImportError:
        return [dict(model_id=m, status="unchecked",
                     detail="huggingface_hub not installed") for m in model_ids]

    out = []
    for m in model_ids:
        s = spec(m)
        try:
            info = model_info(m, token=token)
            out.append(dict(model_id=m, status="ok", lab=s["lab"],
                            tier=s["tier"], license=s["license"],
                            detail=f"{getattr(info, 'downloads', '?')} downloads"))
        except GatedRepoError:
            out.append(dict(model_id=m, status="GATED", lab=s["lab"],
                            tier=s["tier"], license=s["license"],
                            detail="accept the licence on the model page, "
                                   "then `hf auth login`"))
        except RepositoryNotFoundError:
            out.append(dict(model_id=m, status="NOT FOUND", lab=s["lab"],
                            tier=s["tier"], license=s["license"],
                            detail="repo ID wrong or renamed; search the Hub "
                                   "for the current ID"))
        except HfHubHTTPError as e:
            out.append(dict(model_id=m, status="ERROR", lab=s["lab"],
                            tier=s["tier"], license=s["license"],
                            detail=str(e)[:120]))
        except Exception as e:
            out.append(dict(model_id=m, status="ERROR", lab=s["lab"],
                            tier=s["tier"], license=s["license"],
                            detail=str(e)[:120]))
    return out


if __name__ == "__main__":
    import sys
    ids = sys.argv[1:] or DEFAULT_SWEEP
    if len(ids) == 1 and ids[0] in SWEEPS:
        ids = SWEEPS[ids[0]]
    print(f"checking {len(ids)} models...\n")
    for r in check_models(ids):
        flag = "  " if r["status"] == "ok" else "!!"
        print(f"{flag} {r['status']:<10} {r['model_id']:<48} "
              f"{r.get('lab', ''):<10} {r.get('detail', '')}")
