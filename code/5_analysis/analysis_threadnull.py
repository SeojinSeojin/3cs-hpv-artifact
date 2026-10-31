#!/usr/bin/env python3
"""
analysis_threadnull.py — is the parent-reply association a thread effect, or
just shared context?

Replies under a hesitant parent are more often hesitant themselves. Two
things produce that pattern and the raw association cannot separate them:

  (a) the reply responds to the parent, so hesitancy propagates down a thread
  (b) parent and reply simply sit in the same subreddit, the same period and
      the same topic, so both are drawn from a pool where hesitancy is common

A null baseline settles it. Each real (parent, reply) pair is matched with a
random pair drawn from the same subreddit and the same period, so the shared
context is preserved and only the thread link is broken. If the real pairs
agree no more often than the shuffled ones, (b) explains everything. The
excess over the null is the part attributable to the thread itself.

The shuffle is repeated many times so the null carries its own interval
rather than resting on one draw.

USAGE
    python analysis_threadnull.py --entries entries.csv --reps 200
"""
import argparse

import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="entries.csv")
    ap.add_argument("--outcome", default="hesitant")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261024)
    args = ap.parse_args()

    e = pd.read_csv(args.entries)
    y = args.outcome
    rng = np.random.default_rng(args.seed)

    for model, d in e.groupby("model"):
        d = d.dropna(subset=["subreddit", "period"])
        parents = d[["item_id", y]].rename(
            columns={"item_id": "parent_id", y: "parent_y"})
        pairs = d[d.parent_id.notna()].merge(parents, on="parent_id",
                                             how="inner")
        print(f"\n{'=' * 72}\n{model}\n{'=' * 72}")
        if len(pairs) < 50:
            print(f"  only {len(pairs)} linked pairs; skipping")
            continue

        def gap(child_y, parent_y):
            """P(child hesitant | parent hesitant) - P(child | parent not)."""
            ph = parent_y == 1
            if ph.sum() == 0 or (~ph).sum() == 0:
                return np.nan
            return float(child_y[ph].mean() - child_y[~ph].mean())

        observed = gap(pairs[y].to_numpy(), pairs["parent_y"].to_numpy())

        # Null: keep each reply where it is, but give it a parent drawn at
        # random from the same subreddit and period. Shared context survives;
        # the thread link does not.
        pool = {k: g[y].to_numpy()
                for k, g in d.groupby(["subreddit", "period"])}
        keys = list(zip(pairs["subreddit"], pairs["period"]))
        child = pairs[y].to_numpy()
        null = []
        for _ in range(args.reps):
            fake = np.array([
                pool[k][rng.integers(len(pool[k]))] if k in pool and len(pool[k])
                else 0 for k in keys])
            g = gap(child, fake)
            if not np.isnan(g):
                null.append(g)
        null = np.array(null)

        lo, hi = np.percentile(null, [2.5, 97.5])
        # one-sided: how often does the shuffled baseline reach the observed gap
        p = float((null >= observed).mean())
        print(f"  pairs: {len(pairs)}   "
              f"parent hesitant in {pairs['parent_y'].mean():.1%} of them")
        print(f"\n  observed gap      {observed:+.1%}")
        print(f"  shuffled baseline {null.mean():+.1%}  "
              f"(95% of draws {lo:+.1%} to {hi:+.1%})")
        p_txt = f"p = {p:.3f}" if p > 0 else f"p < {1 / args.reps:.3f}"
        print(f"  excess over null  {observed - null.mean():+.1%}   {p_txt}")
        if observed > hi:
            print("  -> the association exceeds what shared subreddit and "
                  "period alone produce")
        else:
            print("  -> shared context accounts for the association; no "
                  "evidence of a thread effect")

        print("\n  by period")
        for per in PERIODS:
            s = pairs[pairs.period == per]
            if len(s) < 50:
                print(f"    {per:<11} n={len(s)} (too few)")
                continue
            o = gap(s[y].to_numpy(), s["parent_y"].to_numpy())
            k2 = list(zip(s["subreddit"], s["period"]))
            c2 = s[y].to_numpy()
            nl = []
            for _ in range(max(50, args.reps // 2)):
                fake = np.array([
                    pool[k][rng.integers(len(pool[k]))]
                    if k in pool and len(pool[k]) else 0 for k in k2])
                g = gap(c2, fake)
                if not np.isnan(g):
                    nl.append(g)
            nl = np.array(nl)
            print(f"    {per:<11} observed {o:+.1%}   null {nl.mean():+.1%}"
                  f"   excess {o - nl.mean():+.1%}   n={len(s)}")


if __name__ == "__main__":
    main()
