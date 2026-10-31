#!/usr/bin/env python3
"""
cache_utils.py — read a finished run's score cache without knowing how it was
produced.

WHY TAG DISCOVERY EXISTS
------------------------
Cache keys include a scorer tag (`llm:think=none`, `nli:maxlen=512`, ...) so
that changing how a model is invoked cannot silently reuse scores computed
under the old configuration. That is the right behaviour for correctness, but
it meant offline analysis had to be told the exact tag string, and passing the
wrong one produced an empty rebuild and an unhelpful "check --tag".

So: never make the user guess. Newer runs write cache/manifest.json recording
the tag per (mode, model). For caches written before that, probe the plausible
tags against the cache and keep whichever one actually resolves.
"""
import hashlib
import json
import os

import numpy as np

from hesitancy_prompts import conditions, CS
from run_hesitancy import SCORER_VERSION, MAX_CHARS

# Every tag the scorers have ever emitted, plus "" for pre-tag caches.
CANDIDATE_TAGS = [""] + \
    [f"llm:think={t}" for t in ("none", "qwen", "harmony", "gemma", "auto")] + \
    [f"nli:maxlen={n}" for n in (512, 1024, 1280, 2048, 4096, 8192)]


def ckey(model, cond_text, text, tag=""):
    raw = f"{SCORER_VERSION}||{model}||{tag}||{cond_text}||{text[:MAX_CHARS]}"
    return hashlib.md5(raw.encode()).hexdigest()


def load_cache(rundir):
    p = os.path.join(rundir, "cache", "scores.json")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    with open(p) as f:
        return json.load(f)


def load_manifest(rundir):
    p = os.path.join(rundir, "cache", "manifest.json")
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def resolve_tag(cache, model, mode, texts, manifest=None, explicit=None,
                probe=40, verbose=True):
    """Find the tag under which this (mode, model) was actually cached.

    Order: an explicit --tag, then the run manifest, then probing. Returns
    (tag, hit_rate). A hit_rate of 0 for every candidate means the cache
    genuinely has nothing for this cell, which is a different problem from a
    wrong tag and is reported as such.
    """
    if explicit:
        return explicit, _hit_rate(cache, model, mode, texts, explicit, probe)

    manifest = manifest or {}
    for k in (f"{mode}|{model}", model):
        if k in manifest:
            t = manifest[k]
            hr = _hit_rate(cache, model, mode, texts, t, probe)
            if hr > 0:
                if verbose:
                    print(f"    tag from manifest: {t!r} ({hr:.0%} hit)")
                return t, hr

    best, best_hr = None, 0.0
    for t in CANDIDATE_TAGS:
        hr = _hit_rate(cache, model, mode, texts, t, probe)
        if hr > best_hr:
            best, best_hr = t, hr
        if hr > 0.95:
            break
    if verbose and best_hr > 0:
        print(f"    tag discovered: {best!r} ({best_hr:.0%} hit)")
    return best, best_hr


def _hit_rate(cache, model, mode, texts, tag, probe):
    """Fraction of a small probe sample present in the cache under `tag`."""
    hits = tries = 0
    for method in ("M1_naive", "M2_facets", "M1_definition"):
        conds = [c for ax in CS for c in conditions(method, mode, ax)]
        for c in conds[:3]:
            for t in texts[:max(1, probe // 3)]:
                tries += 1
                if ckey(model, c["text"], t, tag) in cache:
                    hits += 1
        if tries >= probe:
            break
    return hits / tries if tries else 0.0


def rebuild(cache, model, mode, method, texts, tag="", axis=None):
    """Reconstruct [n_posts, n_conditions] matrices for ONE axis's classifier."""
    conds = conditions(method, mode, axis)
    P = np.full((len(texts), len(conds)), np.nan)
    F = np.zeros((len(texts), len(conds)), dtype=bool)
    for j, c in enumerate(conds):
        for i, t in enumerate(texts):
            hit = cache.get(ckey(model, c["text"], t, tag))
            if hit is not None:
                P[i, j] = hit["p"]
                F[i, j] = hit["fires"]
    return conds, P, F


def diagnose(cache, rundir, preds, verbose=True):
    """Explain an empty rebuild instead of just reporting one."""
    print(f"\n  cache has {len(cache)} entries at "
          f"{os.path.join(rundir, 'cache', 'scores.json')}")
    print(f"  predictions.csv cells: "
          f"{preds[['mode', 'model']].drop_duplicates().to_dict('records')}")
    print("\n  If every tag probes at 0%, the cache does not contain this run's")
    print("  scores. Most likely causes:")
    print("    - SCORER_VERSION was bumped after the run, so old keys no longer")
    print(f"      match (current: {SCORER_VERSION!r})")
    print("    - --cache pointed somewhere else during the run")
    print("    - the cache file was written by a different outdir")
    print("  Re-running the experiment repopulates it; scoring is cached, so")
    print("  only genuinely new (model, condition, post) triples cost anything.")
