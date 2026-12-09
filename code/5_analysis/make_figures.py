#!/usr/bin/env python3
"""
make_figures.py - paper figures from the entry table.

  fig1  crude vs subreddit-standardized rate by period        (Fig 2)
  fig2  monthly rate (3-month rolling) with the vaccine-focused share (Fig 3)
  fig3  rate by community type and period                     (Fig 4)
  fig4  parent-reply gap vs a same-subreddit/period null      (Fig 5)
  fig5  observed vs null gap, one bar pair per model
  sfig  panels A-C (fig1, fig3, fig2) in one figure, for a single model
        and a single dimension                                (S1 and S2 Figs)

Each figure is written as a 300 dpi TIFF (LZW, the format PLOS asks for) and
a 300 dpi PNG for viewing. Figures carry no titles; captions go in the paper.

USAGE
  python make_figures.py --entries results/entries_matched.csv --outcome hesitant
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ap = argparse.ArgumentParser()
ap.add_argument("--entries", default="results/entries_matched.csv")
ap.add_argument("--outcome", default="hesitant", help="or pred_confidence / pred_complacency")
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--figdir", default="results/figs")
ap.add_argument("--dpi", type=int, default=300)
args = ap.parse_args()
OUTCOME, REPS, FIG_DIR, DPI = args.outcome, args.reps, args.figdir, args.dpi
os.makedirs(FIG_DIR, exist_ok=True)
PERIODS = ['PRE_COVID', 'COVID', 'POST_COVID']
PLAB = ['Pre-COVID', 'COVID', 'Post-COVID']
YLAB = {'hesitant': 'Hesitancy rate', 'pred_confidence': 'Confidence hesitancy rate',
        'pred_complacency': 'Complacency hesitancy rate'}.get(OUTCOME, OUTCOME)
from communities import category, ORDER, is_debate   # collection categories
GLAB = {'hpv_focused': 'HPV-focused', 'vaccine_focused': 'Vaccine-focused', 'medical': 'Medical',
        'womens_health': 'Women’s health', 'general_social': 'General social'}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9,
                     'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'legend.frameon': False})

e = pd.read_csv(args.entries, low_memory=False)
e = e[e.period.isin(PERIODS)]
e['group'] = e.subreddit.map(category)
models = sorted(e.model.unique())
SINGLE = len(models) == 1
short = lambda m: 'Ensemble' if m == 'ENSEMBLE' else m.split('/')[-1]
x = np.arange(3)

def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h

def grid(n, w=3.7, h=2.8):
    c = min(n, 2); r = int(np.ceil(n / c))
    f, ax = plt.subplots(r, c, figsize=(w*c, h*r), squeeze=False, sharey=True)
    for a in ax.flat[n:]: a.axis('off')
    return f, ax.flat

def label(a, m):
    """Model name over each panel only when there are several models."""
    if not SINGLE: a.set_title(short(m))

def top_legend(a, ncol):
    """Legend above the axes, clear of the bars."""
    a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=ncol, handlelength=1.2, columnspacing=1.2)

def save(f, name, tight=True):
    if tight: f.tight_layout()
    stem = f'{FIG_DIR}/{name}_{OUTCOME}'
    f.savefig(stem + '.png', dpi=DPI, bbox_inches='tight', facecolor='white')
    # TIFF as flat RGB (no alpha channel), LZW-compressed
    from PIL import Image
    Image.open(stem + '.png').convert('RGB').save(stem + '.tif', dpi=(DPI, DPI), compression='tiff_lzw')
    plt.close(f)

# ---- drawing functions (each fills the axes it is given) ----
def draw_standardized(a, m):
    d = e[e.model == m]
    wts = d[d.period == 'PRE_COVID'].subreddit.value_counts(normalize=True)
    crude, lo, hi, std = [], [], [], []
    for p in PERIODS:
        g = d[d.period == p]; k, n = g[OUTCOME].sum(), len(g)
        crude.append(k/n); l, h = wilson(k, n); lo.append(k/n - l); hi.append(h - k/n)
        r = g.groupby('subreddit')[OUTCOME].mean(); cm = r.index.intersection(wts.index)
        std.append((r[cm] * wts[cm]).sum() / wts[cm].sum())
    w = 0.38
    a.bar(x - w/2, crude, w, yerr=[lo, hi], capsize=3, label='Crude', color='#4C72B0')
    a.bar(x + w/2, std, w, label='Standardized', color='#DD8452')
    a.set_xticks(x, PLAB); a.yaxis.set_major_formatter('{x:.0%}'); label(a, m)

GS = [g for g in ORDER if (e.group == g).any()]
GCOL = dict(zip(ORDER, ['#55A868', '#C44E52', '#4C72B0', '#DD8452', '#8C8C8C']))

def draw_groups(a, m):
    d = e[e.model == m]; w = 0.8 / len(GS)
    for i, g in enumerate(GS):
        v, el, eh = [], [], []
        for p in PERIODS:
            s = d[(d.group == g) & (d.period == p)]; k, n = s[OUTCOME].sum(), len(s)
            if n < 30: v.append(np.nan); el.append(0); eh.append(0); continue
            l, h = wilson(k, n); v.append(k/n); el.append(k/n - l); eh.append(h - k/n)
        a.bar(x + (i - (len(GS) - 1) / 2) * w, v, w, yerr=[el, eh], capsize=2,
              label=GLAB.get(g, g), color=GCOL[g])
    a.set_xticks(x, PLAB); a.yaxis.set_major_formatter('{x:.0%}'); label(a, m)

def draw_monthly(a1, a2, ms):
    for m in ms:
        d = e[e.model == m].dropna(subset=['month'])
        mm = d.groupby('month').agg(n=(OUTCOME, 'size'), k=(OUTCOME, 'sum')).sort_index()
        mm.index = pd.PeriodIndex(mm.index, freq='M').to_timestamp()
        r = mm.k.rolling(3, min_periods=1).sum() / mm.n.rolling(3, min_periods=1).sum()
        a1.plot(r.index, r.values, label=short(m), lw=1.3)
    d0 = e[e.model == ms[0]].dropna(subset=['month'])
    ds = d0.groupby('month').group.apply(lambda s: (s == 'vaccine_focused').mean()).sort_index()
    ds.index = pd.PeriodIndex(ds.index, freq='M').to_timestamp()
    a2.fill_between(ds.index, ds.values, color='gray', alpha=.5, lw=0)
    for a in (a1, a2):
        for t in ('2020-02-01', '2023-05-01'): a.axvline(pd.Timestamp(t), ls='--', c='k', lw=.8)
    a1.set_ylabel(YLAB); a1.yaxis.set_major_formatter('{x:.0%}')
    if len(ms) > 1: a1.legend(ncol=min(len(ms), 5))
    a2.set_ylabel('Vaccine-focused\nshare'); a2.yaxis.set_major_formatter('{x:.0%}')

# ---- 1. crude vs standardized (pre-COVID subreddit mix) ----
f, axs = grid(len(models))
for a, m in zip(axs, models): draw_standardized(a, m)
axs[0].set_ylabel(YLAB); top_legend(axs[0], 2)
save(f, 'fig1_crude_vs_standardized')

# ---- 2. monthly series (3-month rolling) + vaccine-focused share ----
f, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
draw_monthly(a1, a2, models)
save(f, 'fig2_monthly')

# ---- 3. community type x period (cells with n < 30 omitted) ----
f, axs = grid(len(models))
for a, m in zip(axs, models): draw_groups(a, m)
axs[0].set_ylabel(YLAB); top_legend(axs[0], 2)
save(f, 'fig3_community_type')

# ---- S1/S2 Fig: panels A-C for one model and one dimension ----
if SINGLE and OUTCOME != 'hesitant':
    m = models[0]
    f = plt.figure(figsize=(7.5, 7.2))
    g = f.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.32, wspace=0.28)
    aA, aB = f.add_subplot(g[0, 0]), f.add_subplot(g[0, 1])
    gc = g[1, :].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.12)
    aC = f.add_subplot(gc[0]); aC2 = f.add_subplot(gc[1], sharex=aC)
    draw_standardized(aA, m); aA.set_ylabel(YLAB); top_legend(aA, 2)
    draw_groups(aB, m); top_legend(aB, 2)
    draw_monthly(aC, aC2, [m]); plt.setp(aC.get_xticklabels(), visible=False)
    for a, k in ((aA, 'A'), (aB, 'B'), (aC, 'C')):
        a.text(-0.16 if a is not aC else -0.08, 1.12 if a is not aC else 1.02, k, transform=a.transAxes,
               fontsize=12, fontweight='bold', va='bottom')
    f.align_ylabels([aC, aC2])
    save(f, 'sfig_panels', tight=False)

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
    a.hist(null, bins=30, color='gray', alpha=.7, label='Shuffled baseline')
    a.axvline(obs, c='#C44E52', lw=2, label=f'Observed ({obs:+.1%})')
    label(a, m); a.xaxis.set_major_locator(MultipleLocator(0.02)); a.xaxis.set_major_formatter('{x:+.0%}')
    a.set_xlabel('Difference in reply hesitancy rate\n(hesitant minus non-hesitant parent)')
    a.legend(fontsize=8)
    summary.append(dict(model=short(m), observed=obs, null_mean=null.mean(),
                        excess=obs - null.mean(), p=max((null >= obs).mean(), 1/REPS)))
axs[0].set_ylabel('Number of draws')
save(f, 'fig4_thread_null')

s = pd.DataFrame(summary)
if len(s):
    f, a = plt.subplots(figsize=(5.5, 3.0))
    xi = np.arange(len(s))
    a.bar(xi - .2, s.observed, .4, color='#C44E52', label='Observed')
    a.bar(xi + .2, s.null_mean, .4, color='gray', label='Shuffled baseline')
    a.axhline(0, c='k', lw=.6); a.set_xticks(xi, s.model, rotation=15 if len(s) > 2 else 0)
    a.set_ylabel('Parent-reply difference'); a.yaxis.set_major_formatter('{x:+.0%}'); a.legend()
    save(f, 'fig5_thread_decomposed')
    print(s.round(3).to_string(index=False)); print(f'saved figures to {os.path.abspath(FIG_DIR)}')
else:
    print('no parent-reply pairs: fig4/fig5 skipped')
