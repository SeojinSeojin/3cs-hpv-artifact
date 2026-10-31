#!/usr/bin/env python3
"""
analysis_groups.py — do trends differ by community type?
(advisor's Priority 1, step 5)

The crude decline largely disappears once subreddit composition is held
fixed, so the aggregate rate is not the finding. What the per-subreddit
table suggests instead is that the trends run in opposite directions:
hesitancy rises inside clinical-question communities and falls inside
oppositional ones. That pattern is visible by eye in every model, which is
why it needs a formal test rather than a reading of the table.

Subreddits are grouped into three kinds, and a period x group interaction
asks whether the period effect differs between them. A significant
interaction is the claim; the aggregate rate is then a composition artifact
on top of it.

USAGE
    python analysis_groups.py --entries entries.csv
"""
import argparse

import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]

GROUPS = {
    # communities organised around arguing about vaccines
    "debate": {"DebateVaccines", "vaxxhappened", "antivax", "VACCINES",
               "Vaccine", "StopMandatoryVaccine", "skeptic", "unvaccinated"},
    # communities organised around having, or fearing, the condition
    "clinical": {"HPV", "PreCervicalCancer", "Warts", "CervicalCancer",
                 "AskDocs", "HeadandNeckCancer", "HNSCC", "Health",
                 "medicine"},
}


def assign(sub):
    for g, members in GROUPS.items():
        if sub in members:
            return g
    return "other"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="entries.csv")
    ap.add_argument("--outcome", default="hesitant")
    ap.add_argument("--min-cell", type=int, default=30)
    args = ap.parse_args()

    e = pd.read_csv(args.entries)
    e["group"] = e["subreddit"].map(assign)
    y = args.outcome

    unmapped = e[e.group == "other"].subreddit.value_counts()
    if len(unmapped):
        print("ungrouped subreddits (counted as 'other'):")
        print((unmapped.head(8) / e.model.nunique()).astype(int).to_string())

    for model, d in e.groupby("model"):
        print(f"\n{'=' * 72}\n{model}  |  outcome = {y}\n{'=' * 72}")
        print(f"\n  {'group':<10}" + "".join(f"{p:>22}" for p in PERIODS)
              + f"{'Pre->Post':>12}")
        for g in ["debate", "clinical", "other"]:
            s = d[d.group == g]
            if not len(s):
                continue
            row = f"  {g:<10}"
            vals = {}
            for per in PERIODS:
                gg = s[s.period == per]
                if len(gg) < args.min_cell:
                    row += f"{'--':>15} (n={len(gg)})".rjust(22)
                    continue
                k, n = int(gg[y].sum()), len(gg)
                lo, hi = wilson(k, n)
                vals[per] = k / n
                row += f"{k/n:>8.1%} ({lo:.0%}-{hi:.0%}) n={n}".rjust(22)
            if "PRE_COVID" in vals and "POST_COVID" in vals:
                row += f"{vals['POST_COVID'] - vals['PRE_COVID']:>+11.1%}"
            print(row)

        try:
            import statsmodels.formula.api as smf
        except ImportError:
            print("\n  (statsmodels not installed; skipping the test)")
            continue
        dd = d[d.group.isin(["debate", "clinical"])].dropna(
            subset=["period", "group"]).copy()
        if dd.group.nunique() < 2:
            continue
        dd["yv"] = dd[y].astype(int)
        dd["period"] = pd.Categorical(dd["period"], categories=PERIODS)
        dd["group"] = pd.Categorical(dd["group"],
                                     categories=["debate", "clinical"])
        try:
            f = smf.logit("yv ~ C(period) * C(group) + C(entry_type)",
                          data=dd).fit(disp=0, cov_type="cluster",
                                       cov_kwds={"groups": dd["thread_id"]})
            print("\n  period x group interaction "
                  "(reference: PRE_COVID, debate), SEs clustered by thread")
            for k in f.params.index:
                if ":" in k:
                    print(f"    {k:<46}OR {np.exp(f.params[k]):>7.3f}"
                          f"   p={f.pvalues[k]:.4f}")
            sig = any(f.pvalues[k] < 0.05 for k in f.params.index if ":" in k)
            print("\n  -> " + ("the period trend differs between community "
                               "types" if sig else
                               "no evidence that the trend differs by "
                               "community type"))
        except Exception as ex:
            print(f"\n  fit failed: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
