#!/usr/bin/env python3
"""
analysis_ts.py — monthly series and segmented regression (advisor's Priority 4).

Three broad periods hide when a change happened and force the break dates to
be assumed rather than estimated. A monthly proportion, fitted with a
segmented model, lets the level and the slope move at the two policy dates
and reports each separately.

The share of entries from vaccine-focused subreddits (the collection category,
see code/common/communities.py) enters as a covariate,
so a shift in which communities posted that month is not read as a change in
what they said.

USAGE
    python analysis_ts.py --entries entries.csv --outcome hesitant
"""
import argparse
import numpy as np
import pandas as pd

from communities import is_debate   # vaccine-focused collection category
# Breakpoints match the study periods (build_final.py): Covid starts
# 2020-02-01, Post-Covid 2023-05-06. Months are the unit, so May 2023
# (26 of its 31 days are Post-Covid) opens the Post-Covid segment.
COVID_START = "2020-02"
POST_START = "2023-05"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="entries.csv")
    ap.add_argument("--outcome", default="hesitant")
    ap.add_argument("--covid-start", default=COVID_START)
    ap.add_argument("--post-start", default=POST_START)
    ap.add_argument("--out", default="monthly.csv")
    args = ap.parse_args()

    e = pd.read_csv(args.entries)
    e = e[e.month.notna() & (e.month != "NaT")]
    y = args.outcome

    allm = []
    for model, d in e.groupby("model"):
        m = (d.groupby("month")
               .agg(total=(y, "size"), hesitant=(y, "sum"),
                    debate=("subreddit", lambda s: s.map(is_debate).mean()))
               .reset_index())
        m["model"] = model
        m["rate"] = m.hesitant / m.total
        allm.append(m)
    M = pd.concat(allm, ignore_index=True)
    M.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {M.month.nunique()} months x {M.model.nunique()} models")

    for model, m in M.groupby("model"):
        m = m.sort_values("month").reset_index(drop=True)
        m["t"] = np.arange(len(m))
        cs = (m.month >= args.covid_start)
        ps = (m.month >= args.post_start)
        m["covid"] = cs.astype(int)
        m["post"] = ps.astype(int)
        m["t_covid"] = np.where(cs, m.t - m.t[cs].min() if cs.any() else 0, 0)
        m["t_post"] = np.where(ps, m.t - m.t[ps].min() if ps.any() else 0, 0)

        print(f"\n{'='*72}\n{model}\n{'='*72}")
        thin = (m.total < 30).sum()
        print(f"  {len(m)} months, {thin} with fewer than 30 entries "
              f"(unstable, kept but noisy)")
        print(f"  rate: first 6 months {m.rate.head(6).mean():.1%}, "
              f"last 6 {m.rate.tail(6).mean():.1%}")

        try:
            import statsmodels.api as sm
            import statsmodels.formula.api as smf
        except ImportError:
            print("  (statsmodels not installed; skipping the fit)")
            continue
        try:
            # quasi-binomial via weighted GLM on the proportion: the counts
            # differ a lot month to month, so months are weighted by n.
            f = smf.glm("rate ~ t + covid + t_covid + post + t_post + debate",
                        data=m, family=sm.families.Binomial(),
                        freq_weights=m.total).fit()
            print("\n  segmented fit (coef, p)")
            for term in ["t", "covid", "t_covid", "post", "t_post", "debate"]:
                if term in f.params:
                    print(f"    {term:<10}{f.params[term]:>9.4f}"
                          f"   p={f.pvalues[term]:.3f}")
            print("    covid/post = level shift at the break; "
                  "t_covid/t_post = slope change after it")
            resid = f.resid_pearson
            if len(resid) > 2:
                r1 = np.corrcoef(resid[:-1], resid[1:])[0, 1]
                print(f"\n  lag-1 residual autocorrelation: {r1:+.2f}")
                if abs(r1) > 0.3:
                    print("    substantial: the p-values above are optimistic; "
                          "refit with\n    Newey-West or an ARIMA error term "
                          "before quoting them")
        except Exception as ex:
            print(f"  fit failed: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()