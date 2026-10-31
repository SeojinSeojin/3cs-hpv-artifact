#!/usr/bin/env python3
"""
power.py — how big an effect can this design actually detect, and how big an
effect is even available to be found?

Two separate questions get confused when results look "too small to publish":

  1. POWER.     With n posts, what true difference would this experiment
                detect reliably? If the answer is "0.06", then observing
                +0.01 is not evidence of no effect - it is an underpowered
                test, and running more prompt variants will not fix it.

  2. CEILING.   If human annotators only agree with each other at kappa 0.6,
                a classifier cannot exceed roughly that agreement either. All
                methods pile up just under the ceiling, differences compress,
                and no prompt engineering can separate them. The fix is better
                labels or a cleaner task, not better prompts.

THE THING NOT TO DO
-------------------
The natural response to a small delta is to try more prompt variants until one
clears significance. With 3 methods x 3 modes x several models there are
already ~21 cells; testing until something wins is the garden of forking
paths, and the winner will not replicate. If you keep searching, pre-register
the primary contrast and apply a multiplicity correction to the rest - this
script reports how much the correction costs.

USAGE
    python power.py --n 556 --base-f1 0.70
    python power.py --n 556 --base-f1 0.70 --target-delta 0.03
    python power.py --observed-discordant 83 83
"""
import argparse
import numpy as np

try:
    from scipy.stats import binomtest, norm
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def mcnemar_power(n, p_disc, odds, alpha=0.05, sims=4000, seed=0):
    """Power of McNemar's test.

    n       posts
    p_disc  fraction of posts where the two methods disagree
    odds    among discordant pairs, odds that B is the correct one
    """
    rng = np.random.default_rng(seed)
    p_b = odds / (1.0 + odds)
    hits = 0
    for _ in range(sims):
        nd = rng.binomial(n, p_disc)
        if nd == 0:
            continue
        b = rng.binomial(nd, p_b)
        if HAVE_SCIPY:
            if binomtest(b, nd, 0.5).pvalue < alpha:
                hits += 1
        else:
            z = (b - nd / 2) / np.sqrt(nd / 4)
            if abs(z) > 1.96:
                hits += 1
    return hits / sims


def n_for_power(p_disc, odds, target=0.80, alpha=0.05, hi=20000):
    """Smallest n reaching `target` power, by binary search over simulations."""
    lo = 50
    while lo < hi:
        mid = (lo + hi) // 2
        if mcnemar_power(mid, p_disc, odds, alpha, sims=1500) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def detectable_delta(n, base, sims=3000, alpha=0.05, seed=0):
    """Smallest accuracy difference detectable at 80% power, by search."""
    for d in np.arange(0.01, 0.25, 0.01):
        # translate an accuracy delta into discordant-pair asymmetry
        p_disc = 2 * base * (1 - base) + d
        p_disc = min(max(p_disc, 0.05), 0.9)
        odds = (p_disc / 2 + d / 2) / max(p_disc / 2 - d / 2, 1e-6)
        if mcnemar_power(n, p_disc, odds, alpha, sims=1200, seed=seed) >= 0.80:
            return float(d)
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=556)
    ap.add_argument("--base-f1", type=float, default=0.70)
    ap.add_argument("--target-delta", type=float, default=None)
    ap.add_argument("--observed-discordant", type=int, nargs=2, default=None,
                    metavar=("N01", "N10"))
    ap.add_argument("--cells", type=int, default=21,
                    help="how many method x mode x model cells you tested")
    args = ap.parse_args()

    W = 74
    print("=" * W)
    print(f"POWER  (n={args.n})")
    print("=" * W)

    if args.observed_discordant:
        b, c = args.observed_discordant
        nd = b + c
        print(f"\nObserved discordant pairs: {b} + {c} = {nd} "
              f"({nd / args.n:.1%} of posts)")
        print("Power to detect a given split among those pairs:")
        for odds, lab in ((1.5, "60/40"), (2.0, "67/33"), (3.0, "75/25")):
            pw = mcnemar_power(args.n, nd / args.n, odds)
            print(f"  {lab:<6} split -> power {pw:.0%}"
                  + ("   (adequate)" if pw >= .8 else "   (UNDERPOWERED)"))

    d = detectable_delta(args.n, args.base_f1)
    print(f"\nSmallest accuracy difference detectable at 80% power: "
          f"~{d:.3f}")
    print(f"  So any observed delta below ~{d:.3f} is inconclusive, not null.")
    print("  Running more prompt variants does not change this number. Only")
    print("  more labelled posts, or a lower-noise task, does.")

    if args.target_delta:
        p_disc = 2 * args.base_f1 * (1 - args.base_f1) + args.target_delta
        odds = ((p_disc / 2 + args.target_delta / 2)
                / max(p_disc / 2 - args.target_delta / 2, 1e-6))
        need = n_for_power(min(p_disc, 0.9), odds)
        print(f"\nTo detect a true delta of {args.target_delta:.3f} at 80% power:")
        print(f"  need roughly n = {need} posts "
              f"({need / args.n:.1f}x your current {args.n})")

    print("\n" + "=" * W)
    print("MULTIPLICITY")
    print("=" * W)
    print(f"\nYou have ~{args.cells} cells. If the reported winner is chosen")
    print("after looking at all of them, the honest threshold is not 0.05:")
    print(f"  Bonferroni alpha = 0.05 / {args.cells} = {0.05 / args.cells:.4f}")
    fam = 1 - 0.95 ** args.cells
    print(f"  chance of at least one spurious 'significant' cell at alpha=.05:"
          f" {fam:.0%}")
    print("\n  This is why a pre-registered primary contrast matters more than")
    print("  a bigger number. One declared test at alpha=.05 is stronger")
    print(f"  evidence than the best of {args.cells} undeclared ones.")

    print("\n" + "=" * W)
    print("CEILING")
    print("=" * W)
    print("""
Every method in your run lands between 0.60 and 0.75 macro-F1. That pattern -
a tight band that prompt changes barely move - is what a LABEL CEILING looks
like. Before concluding the prompts are equivalent, establish the ceiling:

  1. Double-annotate a sample (say 100 posts) with a second annotator and
     compute Cohen's kappa on the post-level hesitant label.
  2. Compute what macro-F1 a *second human* would score against your gold.
     That is the realistic upper bound for any model.
  3. If human-vs-gold is ~0.75, then models at 0.72 are essentially at
     ceiling, no prompt will separate them, and that is a finding worth
     reporting in itself: the task as operationalised is saturated.

Your gold is derived as "any annotated axis on its hesitancy pole", with axes
frequently unannotated. Rows where two axes are labelled and the third is not
get label 0 even when the missing axis might have been hesitant. That is a
concrete, measurable noise source pushing the ceiling down. Run
--gold-policy complete and compare: if all methods rise together, the ceiling
was the limit, not the prompts.
""")


if __name__ == "__main__":
    main()
