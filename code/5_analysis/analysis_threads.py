#!/usr/bin/env python3
"""
analysis_threads.py — do hesitant posts attract hesitant replies?
(advisor's Priority 5)

None of the reviewed studies looked at how comments relate to the post they
sit under, so this is the part of the design with no direct precedent. Two
questions:

  1. Are comments under a hesitant post more often hesitant themselves?
  2. Did that association strengthen or weaken over time, i.e. did hesitant
     threads become more self-reinforcing?

Comments within a thread are not independent, so the model clusters standard
errors by thread rather than treating each comment as a fresh observation.

USAGE
    python analysis_threads.py --entries entries.csv
"""
import argparse
import numpy as np
import pandas as pd

PERIODS = ["PRE_COVID", "COVID", "POST_COVID"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default="entries.csv")
    ap.add_argument("--outcome", default="hesitant")
    args = ap.parse_args()

    e = pd.read_csv(args.entries)
    y = args.outcome

    # Only 46% of comments record a parent, and none of those parents is a
    # submission: the sheet stores reply-to-reply links but not the thread's
    # originating post. So the pairing here is comment-to-parent-comment, not
    # comment-to-post. The question is the same in shape (does a hesitant
    # message draw hesitant replies?) but it is one level down, and it should
    # be described that way rather than as a post-reply result.
    for model, d in e.groupby("model"):
        parents = d[["item_id", y]].rename(
            columns={"item_id": "parent_id", y: "parent_hesitant"})
        com = d[d.parent_id.notna()].merge(parents, on="parent_id",
                                           how="inner")
        print(f"\n{'='*72}\n{model}\n{'='*72}")
        if not len(com):
            print("  no replies could be paired with their parent")
            continue
        print(f"  {len(com)} replies linked to "
              f"{com.parent_id.nunique()} parent comments")

        print("\n  comment hesitancy by parent")
        for pv, g in com.groupby("parent_hesitant"):
            tag = "hesitant" if pv == 1 else "not hesitant"
            print(f"    parent {tag:<14} {g[y].mean():6.1%}   n={len(g)}")
        diff = (com[com.parent_hesitant == 1][y].mean()
                - com[com.parent_hesitant == 0][y].mean())
        print(f"    difference {diff:+.1%}")

        print("\n  by period")
        for per in PERIODS:
            g = com[com.period == per]
            if len(g) < 50:
                print(f"    {per:<11} n={len(g)} (too few)")
                continue
            a = g[g.parent_hesitant == 1][y].mean()
            b = g[g.parent_hesitant == 0][y].mean()
            print(f"    {per:<11} hesitant parent {a:6.1%} vs "
                  f"{b:6.1%}   diff {a-b:+.1%}   n={len(g)}")

        try:
            import statsmodels.formula.api as smf
        except ImportError:
            print("\n  (statsmodels not installed; skipping the fit)")
            continue
        c = com.dropna(subset=["period", "subreddit"]).copy()
        c["yv"] = c[y].astype(int)
        c["period"] = pd.Categorical(c["period"], categories=PERIODS)
        # A subreddit whose paired replies all have the same label has a fixed
        # effect at +/- infinity, so the fit does not converge; it carries no
        # information about the parent effect, so drop it.
        share = c.groupby("subreddit")["yv"].transform("mean")
        drop = sorted(c.loc[(share == 0) | (share == 1), "subreddit"].unique())
        if drop:
            print(f"\n  dropped {len(drop)} subreddit(s) whose paired replies "
                  f"all have the same label ({(c.subreddit.isin(drop)).sum()} "
                  f"pairs): {', '.join(drop)}")
            c = c[~c.subreddit.isin(drop)]
        try:
            f = smf.logit("yv ~ parent_hesitant * C(period) + C(subreddit)",
                          data=c).fit(disp=0,
                                      cov_type="cluster",
                                      cov_kwds={"groups": c["thread_id"]})
            print(f"\n  logit, SEs clustered by thread (n = {len(c)}, "
                  f"converged: {f.mle_retvals['converged']})")
            for k in f.params.index:
                if "parent_hesitant" in k:
                    print(f"    {k:<42}OR {np.exp(f.params[k]):>7.3f}"
                          f"   p={f.pvalues[k]:.3f}")
            print("    The interaction terms test whether the parent-child "
                  "association\n    changed across periods.")
        except Exception as ex:
            print(f"\n  fit failed: {type(ex).__name__}: {ex}")


if __name__ == "__main__":
    main()
