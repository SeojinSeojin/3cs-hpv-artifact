#!/usr/bin/env python3
"""
analysis_mix.py — is the decline real, or does it come from community mix?
(advisor's Priority 1)

Pre-COVID posts come disproportionately from debate-oriented subreddits,
where hesitancy runs near 66%, while later periods lean on clinical-question
subreddits at 10-15%. A crude rate that falls across periods can therefore
reflect a change in where people posted rather than a change in what they
said. Three estimates are reported side by side:

  crude          the raw rate per period
  standardized   each period's subreddit-specific rates reweighted to the
                 pre-COVID mix, so composition is held fixed
  adjusted       period odds ratios from a logistic model with subreddit
                 fixed effects, compared against the same model without them

If the standardized rate stays flat while the crude rate falls, the decline
is composition. If both fall together, it is not.

USAGE
    python analysis_mix.py --entries entries.csv --axis hesitant
"""
import argparse

import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]
MIN_CELL = 30


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def standardize(df, outcome, weights):
    """Direct standardization: each period's subreddit rates, reweighted to a
    fixed mix. Subreddits absent from a period are dropped and the remaining
    weights renormalised, which is reported so the reader knows the coverage."""
    out = {}
    for per in PERIODS:
        g = df[df.period == per]
        if not len(g):
            continue
        r = g.groupby("subreddit")[outcome].mean()
        common = r.index.intersection(weights.index)
        w = weights[common]
        out[per] = dict(rate=float((r[common] * w).sum() / w.sum()),
                        coverage=float(w.sum()), n=len(g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="entries.csv")
    ap.add_argument("--axis", default="hesitant",
                    choices=["hesitant", "pred_confidence", "pred_complacency"])
    ap.add_argument("--model", default=None, help="restrict to one model")
    args = ap.parse_args()

    e = pd.read_csv(args.entries)
    if args.model:
        e = e[e.model == args.model]
    y = args.axis

    for model, d in e.groupby("model"):
        print(f"\n{'=' * 72}\n{model}  |  outcome = {y}\n{'=' * 72}")

        print("\ncrude rate by period")
        for per in PERIODS:
            g = d[d.period == per]
            if not len(g):
                continue
            k, n = int(g[y].sum()), len(g)
            lo, hi = wilson(k, n)
            print(f"  {per:<11} {k/n:6.1%}  ({lo:.1%}-{hi:.1%})   n={n}")

        # subreddit x period, flagging thin cells
        t = d.pivot_table(index="subreddit", columns="period", values=y,
                          aggfunc=["mean", "size"])
        subs = (d.subreddit.value_counts().head(8).index)
        print("\nrate by subreddit and period (n<30 shown as --)")
        hdr = "  " + f"{'subreddit':<18}" + "".join(f"{p:>22}" for p in PERIODS)
        print(hdr)
        for s in subs:
            row = f"  {s:<18}"
            for per in PERIODS:
                g = d[(d.subreddit == s) & (d.period == per)]
                if len(g) < MIN_CELL:
                    row += f"{'--':>14} (n=" + f"{len(g)})".ljust(5)
                else:
                    row += f"{g[y].mean():>13.1%} (n={len(g)})".rjust(22)
            print(row)

        # standardized to the pre-COVID mix
        pre = d[d.period == "PRE_COVID"]
        if len(pre):
            w = pre.subreddit.value_counts(normalize=True)
            st = standardize(d, y, w)
            print("\nstandardized to the PRE_COVID subreddit mix")
            for per in PERIODS:
                if per not in st:
                    continue
                s = st[per]
                print(f"  {per:<11} {s['rate']:6.1%}"
                      f"   (covers {s['coverage']:.0%} of the Pre mix)")
            if len(st) >= 2:
                crude_drop = (d[d.period == "PRE_COVID"][y].mean()
                              - d[d.period == PERIODS[-1]][y].mean())
                std_drop = st["PRE_COVID"]["rate"] - st[PERIODS[-1]]["rate"]
                print(f"\n  Pre->Post change:  crude {-crude_drop:+.1%}"
                      f"   standardized {-std_drop:+.1%}")
                if abs(std_drop) < abs(crude_drop) * 0.5:
                    print("  -> most of the crude decline is composition")
                elif abs(std_drop) > abs(crude_drop) * 0.8:
                    print("  -> the decline survives adjustment")
                else:
                    print("  -> composition explains part of the decline")

        # logistic adjustment
        try:
            import statsmodels.formula.api as smf
        except ImportError:
            print("\n  (statsmodels not installed; skipping the model fit)")
            continue
        dd = d.dropna(subset=["subreddit", "period"]).copy()
        dd["period"] = pd.Categorical(dd["period"], categories=PERIODS)
        dd["y"] = dd[y].astype(int)
        try:
            m0 = smf.logit("y ~ C(period) + C(entry_type)", data=dd).fit(disp=0)
            m1 = smf.logit("y ~ C(period) + C(entry_type) + C(subreddit)",
                           data=dd).fit(disp=0)
            print("\nperiod odds ratios (reference = PRE_COVID)")
            print(f"  {'term':<28}{'unadjusted':>12}{'+subreddit':>12}")
            for t_ in [p for p in PERIODS[1:]]:
                key = f"C(period)[T.{t_}]"
                if key in m0.params and key in m1.params:
                    print(f"  {t_:<28}{np.exp(m0.params[key]):>12.3f}"
                          f"{np.exp(m1.params[key]):>12.3f}")
            print("  Shrinkage toward 1.0 after adding subreddit means the "
                  "period effect\n  was partly community mix. Standard errors "
                  "here ignore thread clustering;\n  see analysis_threads.py "
                  "for a clustered fit.")
        except Exception as ex:
            print(f"\n  model fit failed: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
