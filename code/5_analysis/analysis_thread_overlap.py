#!/usr/bin/env python3
"""
analysis_thread_overlap.py - does the parent-reply association survive when
the reply shares little wording with its parent?

Replies that quote or reuse the parent's words may get similar scores for
lexical reasons. For each model the gap P(reply hesitant | parent hesitant)
- P(reply hesitant | parent not) is compared with a null that keeps
subreddit and period but shuffles the parent, on all pairs, on low-overlap
pairs without a quote, and on the rest.

USAGE
  python analysis_thread_overlap.py --entries results/entries_matched.csv --sheet data/raw/hpv_all.xlsx
"""
import argparse, os, re
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--entries", default="results/entries_matched.csv")
ap.add_argument("--sheet", default="data/raw/hpv_all.xlsx")
ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
ap.add_argument("--reps", type=int, default=500)
ap.add_argument("--out", default="results/thread_overlap_check.csv")
ap.add_argument("--figdir", default="results/figs")
args = ap.parse_args()
SHEET, SHEET_NAME, REPS = args.sheet, args.sheet_name, args.reps
rng = np.random.default_rng(20261026)
short = lambda m: str(m).split("/")[-1]
e = pd.read_csv(args.entries, low_memory=False)

x = pd.read_excel(SHEET, sheet_name=SHEET_NAME)
body = dict(zip(x['entry_id'].astype(str), x['body'].fillna('').astype(str)))
STOP = set('the and for that this with you are was have not but they what your from just its can '
           'all about would there their will been get one like his her she him had has were out who '
           'more some them than then also when how any our which into very even only'.split())
toks = lambda s: {w for w in re.findall(r'[a-z]{3,}', s.lower()) if w not in STOP}

def gap(c, p_):
    a, b = c[p_ == 1], c[p_ == 0]
    return a.mean() - b.mean() if len(a) and len(b) else np.nan

out = []
for m in sorted(e.model.unique()):
    d = e[e.model == m].dropna(subset=['subreddit', 'period'])
    par = d[['item_id', 'hesitant']].rename(columns={'item_id': 'parent_id', 'hesitant': 'py'})
    pr = d[d.parent_id.notna()].merge(par, on='parent_id').reset_index(drop=True)
    cb = pr.item_id.map(body).fillna(''); pb = pr.parent_id.map(body).fillna('')
    pr['quote'] = cb.str.contains(r'(?m)^\s*(?:>|&gt;)')
    pr['jacc'] = [len(a & b) / len(a | b) if a | b else 0.0
                  for a, b in zip(cb.map(toks), pb.map(toks))]
    med = pr.jacc.median()
    pool = {k: g.hesitant.to_numpy() for k, g in d.groupby(['subreddit', 'period'])}
    subsets = {'all pairs': np.ones(len(pr), bool),
               'low overlap, no quote': (~pr.quote & (pr.jacc <= med)).to_numpy(),
               'high overlap or quote': (pr.quote | (pr.jacc > med)).to_numpy()}
    for name, mask in subsets.items():
        s = pr[mask].reset_index(drop=True)
        if len(s) < 50: continue
        c = s.hesitant.to_numpy(); obs = gap(c, s.py.to_numpy())
        fake = np.zeros((REPS, len(s)))
        for k, idx in s.groupby(['subreddit', 'period']).indices.items():
            fake[:, idx] = rng.choice(pool[k], size=(REPS, len(idx)))
        null = np.array([gap(c, f) for f in fake]); null = null[~np.isnan(null)]
        lo, hi = np.percentile(null, [2.5, 97.5])
        out.append(dict(model=short(m), subset=name, n=len(s), observed=obs,
                        null_mean=null.mean(), null_hi=hi, excess=obs - null.mean(),
                        p=max((null >= obs).mean(), 1 / REPS), survives=obs > hi))
    print(f'{short(m)}: {pr.quote.mean():.0%} of replies quote the parent; median word overlap {med:.2f}')

r = pd.DataFrame(out); r.to_csv(args.out, index=False)
print('\nSTEP 2: parent-reply gap vs same-subreddit/period null')
print(r.round(3).to_string(index=False))


# figure
r['thr'] = r.null_hi - r.null_mean
names = ['all pairs', 'low overlap, no quote']; cols = ['#C44E52', '#4C72B0']
ms = sorted(r.model.unique()); xi = np.arange(len(ms)); w = .38
f, a = plt.subplots(figsize=(7.5, 3.6))
for j, (nm, col) in enumerate(zip(names, cols)):
    s = r[r.subset == nm].set_index('model').reindex(ms); xs = xi + (j - .5) * w
    a.bar(xs, s.excess, w, color=col, label=nm)
    a.hlines(s.thr, xs - w/2, xs + w/2, colors='k', lw=1.6,
             label='significance line (null 97.5%)' if j == 0 else None)
    for x0, ex, th, sv in zip(xs, s.excess, s.thr, s.survives):
        if sv == True: a.text(x0, max(ex, th) + .004, '*', ha='center', fontsize=14)
a.set_ylim(top=max(r.excess.max(), r.thr.max()) * 1.2)
a.axhline(0, c='k', lw=.6); a.set_xticks(xi, ms, rotation=15)
a.yaxis.set_major_formatter('{x:+.0%}'); a.set_ylabel('excess over null')
a.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.28), ncol=3)
a.set_title('Parent-reply excess over shared-context null (bar above line = significant)', fontsize=9)
a.spines[['top', 'right']].set_visible(False); f.tight_layout()
os.makedirs(args.figdir, exist_ok=True)
f.savefig(f'{args.figdir}/fig6_thread_overlap.png', bbox_inches='tight')
print(f'wrote {args.out} and {args.figdir}/fig6_thread_overlap.png')
