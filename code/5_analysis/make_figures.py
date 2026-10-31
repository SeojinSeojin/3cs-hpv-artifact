#!/usr/bin/env python3
"""
make_figures.py - paper figures from the entry table.

  fig1  crude vs subreddit-standardized rate by period
  fig2  monthly rate (3-month rolling) with the debate-subreddit share
  fig3  rate by community type and period
  fig4  parent-reply gap vs a same-subreddit/period null
  fig5  observed vs null gap, one bar pair per model

USAGE
  python make_figures.py --entries results/entries_matched.csv --outcome hesitant
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--entries", default="results/entries_matched.csv")
ap.add_argument("--outcome", default="hesitant", help="or pred_confidence / pred_complacency")
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--figdir", default="results/figs")
args = ap.parse_args()
OUTCOME, REPS, FIG_DIR = args.outcome, args.reps, args.figdir
os.makedirs(FIG_DIR, exist_ok=True)
PERIODS = ['PRE_COVID', 'COVID', 'POST_COVID']
PLAB = ['Pre', 'Covid', 'Post']
GROUPS = {
    'debate': {'DebateVaccines','vaxxhappened','antivax','VACCINES','Vaccine',
               'StopMandatoryVaccine','skeptic','unvaccinated'},
    'clinical': {'HPV','PreCervicalCancer','Warts','CervicalCancer','AskDocs',
                 'HeadandNeckCancer','HNSCC','Health','medicine'}}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10})

e = pd.read_csv(args.entries, low_memory=False)
e = e[e.period.isin(PERIODS)]
e['group'] = e.subreddit.map(lambda s: next((g for g, m in GROUPS.items() if s in m), 'other'))
models = sorted(e.model.unique())
short = lambda m: m.split('/')[-1]

def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

def grid(n):
    c = min(n, 2); r = int(np.ceil(n / c))
    f, ax = plt.subplots(r, c, figsize=(5.2*c, 3.6*r), squeeze=False, sharey=True)
    for a in ax.flat[n:]: a.axis('off')
    return f, ax.flat

def save(f, name):
    f.tight_layout(); f.savefig(f'{FIG_DIR}/{name}_{OUTCOME}.png', bbox_inches='tight'); plt.close(f)

# ---- 1. crude vs standardized (Pre-Covid subreddit mix) ----
f, axs = grid(len(models)); x = np.arange(3); w = 0.38
for a, m in zip(axs, models):
    d = e[e.model == m]
    wts = d[d.period == 'PRE_COVID'].subreddit.value_counts(normalize=True)
    crude, lo, hi, std = [], [], [], []
    for p in PERIODS:
        g = d[d.period == p]; k, n = g[OUTCOME].sum(), len(g)
        crude.append(k/n); l, h = wilson(k, n); lo.append(k/n - l); hi.append(h - k/n)
        r = g.groupby('subreddit')[OUTCOME].mean(); cm = r.index.intersection(wts.index)
        std.append((r[cm] * wts[cm]).sum() / wts[cm].sum())
    a.bar(x - w/2, crude, w, yerr=[lo, hi], capsize=3, label='crude', color='#4C72B0')
    a.bar(x + w/2, std, w, label='standardized', color='#DD8452')
    a.set_xticks(x, PLAB); a.set_title(short(m)); a.yaxis.set_major_formatter('{x:.0%}')
axs[0].legend(frameon=False); f.suptitle(f'{OUTCOME}: crude vs subreddit-standardized', y=1.02)
save(f, 'fig1_crude_vs_standardized')

# ---- 2. monthly series (3-month rolling) + debate share ----
f, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
for m in models:
    d = e[e.model == m].dropna(subset=['month'])
    mm = d.groupby('month').agg(n=(OUTCOME, 'size'), k=(OUTCOME, 'sum')).sort_index()
    mm.index = pd.PeriodIndex(mm.index, freq='M').to_timestamp()
    r = mm.k.rolling(3, min_periods=1).sum() / mm.n.rolling(3, min_periods=1).sum()
    a1.plot(r.index, r.values, label=short(m), lw=1.5)
d0 = e[e.model == models[0]].dropna(subset=['month'])
ds = d0.groupby('month').group.apply(lambda s: (s == 'debate').mean()).sort_index()
ds.index = pd.PeriodIndex(ds.index, freq='M').to_timestamp()
a2.fill_between(ds.index, ds.values, color='gray', alpha=.5)
for a in (a1, a2):
    for t in ('2020-03-01', '2023-05-01'): a.axvline(pd.Timestamp(t), ls='--', c='k', lw=.8)
a1.set_ylabel(f'{OUTCOME} rate'); a1.yaxis.set_major_formatter('{x:.0%}'); a1.legend(frameon=False, ncol=4)
a2.set_ylabel('debate share'); a2.yaxis.set_major_formatter('{x:.0%}')
a1.set_title('Monthly rate (3-month rolling); dashed = Covid start, PHE end')
save(f, 'fig2_monthly')

# ---- 3. community type x period ----
f, axs = grid(len(models)); gs = ['debate', 'clinical', 'other']; w = 0.27
cols = {'debate': '#C44E52', 'clinical': '#55A868', 'other': '#8C8C8C'}
for a, m in zip(axs, models):
    d = e[e.model == m]
    for i, g in enumerate(gs):
        v, el, eh = [], [], []
        for p in PERIODS:
            s = d[(d.group == g) & (d.period == p)]; k, n = s[OUTCOME].sum(), len(s)
            if n < 30: v.append(np.nan); el.append(0); eh.append(0); continue
            l, h = wilson(k, n); v.append(k/n); el.append(k/n - l); eh.append(h - k/n)
        a.bar(x + (i-1)*w, v, w, yerr=[el, eh], capsize=2, label=g, color=cols[g])
    a.set_xticks(x, PLAB); a.set_title(short(m)); a.yaxis.set_major_formatter('{x:.0%}')
axs[0].legend(frameon=False); f.suptitle(f'{OUTCOME} by community type (cells n<30 omitted)', y=1.02)
save(f, 'fig3_community_type')

# ---- 4. parent-reply: observed gap vs same-subreddit/period null ----
rng = np.random.default_rng(20261024)
f, axs = grid(len(models)); summary = []
for a, m in zip(axs, models):
    d = e[e.model == m].dropna(subset=['subreddit'])
    par = d[['item_id', OUTCOME]].rename(columns={'item_id': 'parent_id', OUTCOME: 'py'})
    pr = d[d.parent_id.notna()].merge(par, on='parent_id')
    if len(pr) < 50: a.set_title(f'{short(m)}: too few pairs'); continue
    child = pr[OUTCOME].to_numpy(); py = pr.py.to_numpy()
    gap = lambda c, p: c[p == 1].mean() - c[p == 0].mean()
    obs = gap(child, py)
    pool = {k: g[OUTCOME].to_numpy() for k, g in d.groupby(['subreddit', 'period'])}
    fake = np.zeros((REPS, len(pr)))
    for k, idx in pr.groupby(['subreddit', 'period']).indices.items():
        fake[:, idx] = rng.choice(pool[k], size=(REPS, len(idx)))
    null = np.array([gap(child, r) for r in fake])
    a.hist(null, bins=30, color='gray', alpha=.7, label='null (shuffled parent)')
    a.axvline(obs, c='#C44E52', lw=2, label=f'observed {obs:+.1%}')
    a.set_title(f'{short(m)}  (n={len(pr)} pairs)'); a.xaxis.set_major_formatter('{x:+.0%}')
    a.legend(frameon=False, fontsize=8)
    summary.append(dict(model=short(m), observed=obs, null_mean=null.mean(),
                        excess=obs - null.mean(), p=max((null >= obs).mean(), 1/REPS)))
f.suptitle('P(reply hesitant | parent hesitant) minus P(... | parent not)', y=1.02)
save(f, 'fig4_thread_null')

s = pd.DataFrame(summary); f, a = plt.subplots(figsize=(6, 3.2))
xi = np.arange(len(s))
a.bar(xi - .2, s.observed, .4, color='#C44E52', label='observed')
a.bar(xi + .2, s.null_mean, .4, color='gray', label='null (shared context only)')
a.axhline(0, c='k', lw=.6); a.set_xticks(xi, s.model, rotation=15)
a.yaxis.set_major_formatter('{x:+.0%}'); a.legend(frameon=False); a.set_title('Parent-reply gap: observed vs null'); save(f, 'fig5_thread_decomposed')
print(s.round(3).to_string(index=False)); print(f'saved PNGs to {os.path.abspath(FIG_DIR)}')
