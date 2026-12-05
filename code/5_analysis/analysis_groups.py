#!/usr/bin/env python3
"""
analysis_groups.py — do trends differ by community type?
(advisor's Priority 1, step 5)

The crude decline largely disappears once subreddit composition is held
fixed, so the aggregate rate is not the finding. This asks whether the period
trend differs between kinds of community.

Communities are the collection categories fixed in the scraper
(code/common/communities.py): hpv_focused, vaccine_focused, medical,
womens_health, general_social. They were set before any data were seen and
the collection cannot be repeated, so no grouping is chosen after the fact.
A period x category interaction (reference: vaccine_focused), with standard
errors clustered by thread, tests whether the trends differ. Categories with
fewer than --min-cell entries in any period are left out of the model.

USAGE
    python analysis_groups.py --entries entries.csv
"""
import argparse

import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]

from communities import category, ORDER   # collection categories (scrape-reddit.py)

REF = "vaccine_focused"   # reference group in the interaction model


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
    e["group"] = e["subreddit"].map(category)
    y = args.outcome

    unmapped = e[e.group == "other"].subreddit.value_counts()
    if len(unmapped):
        print("ungrouped subreddits (counted as 'other'):")
        print((unmapped.head(8) / e.model.nunique()).astype(int).to_string())

    for model, d in e.groupby("model"):
        print(f"\n{'=' * 72}\n{model}  |  outcome = {y}\n{'=' * 72}")
        print(f"\n  {'group':<16}" + "".join(f"{p:>22}" for p in PERIODS)
              + f"{'Pre->Post':>12}")
        for g in ORDER + ["other"]:
            s = d[d.group == g]
            if not len(s):
                continue
            row = f"  {g:<16}"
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
        # groups with enough entries in every period; the rest would make the
        # interaction terms inestimable
        ok = [g for g in ORDER
              if all((d[(d.group == g) & (d.period == p)].shape[0] >= args.min_cell) for p in PERIODS)]
        if REF not in ok or len(ok) < 2:
            print(f"\n  interaction skipped: groups with >= {args.min_cell} per period: {ok}")
            continue
        dd = d[d.group.isin(ok)].dropna(subset=["period", "group"]).copy()
        dd["yv"] = dd[y].astype(int)
        dd["period"] = pd.Categorical(dd["period"], categories=PERIODS)
        dd["group"] = pd.Categorical(dd["group"],
                                     categories=[REF] + [g for g in ok if g != REF])
        try:
            f = smf.logit("yv ~ C(period) * C(group) + C(entry_type)",
                          data=dd).fit(disp=0, cov_type="cluster",
                                       cov_kwds={"groups": dd["thread_id"]})
            print("\n  period x group interaction "
                  f"(reference: PRE_COVID, {REF}), SEs clustered by thread")
            for k in f.params.index:
                if ":" in k:
                    print(f"    {k:<52}OR {np.exp(f.params[k]):>7.3f}"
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