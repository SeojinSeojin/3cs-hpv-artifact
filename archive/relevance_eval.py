#!/usr/bin/env python3
"""
relevance_eval.py - how accurate is the relevance filter on the labelled set?

Reads what run_relevance.py --gold wrote (no GPU) and reports, per model x
prompt, plus a 4-model ensemble and two keyword baselines:
  AUC with bootstrap CI, sensitivity/specificity at 0.5, and out-of-fold
  thresholds (Youden, and "keep >=95% of relevant posts").
Also writes an ROC figure and a list of posts most models get wrong.

The labelled set is balanced, so its precision is not the corpus precision.
--prev sets the assumed relevant share of the corpus for PPV/NPV.

USAGE
  python relevance_eval.py --rundir results/relevance
  python relevance_eval.py --rundir results/relevance --prev 0.5 --prompt R2_definition
"""
import argparse, os
import matplotlib
matplotlib.use("Agg")

ap = argparse.ArgumentParser()
ap.add_argument("--rundir", default="results/relevance")
ap.add_argument("--prev", type=float, default=0.6,
                help="assumed relevant share of the corpus, for PPV/NPV only")
ap.add_argument("--prompt", default=None,
                help="prompt for the error list (default: best mean AUC)")
ap.add_argument("--figdir", default="figs")
args = ap.parse_args()
RUN_DIR, PREV = args.rundir, args.prev

import glob, re, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

gold = pd.read_csv(f'{RUN_DIR}/gold_used.csv')
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{RUN_DIR}/gold_*.csv'))
               if not f.endswith('gold_used.csv')], ignore_index=True)
S['entry_id'] = S.entry_id.astype(str); gold['entry_id'] = gold.entry_id.astype(str)

# keyword baselines: what a regex filter gets you for free
HPV = re.compile(r'\b(?:hpv|gardasil|cervarix|papilloma\w*)', re.I)
VAX = re.compile(r'(?:vaccin\w*|\bvax\w*|\bshots?\b|\bjabs?\b|gardasil|cervarix|\bdoses?\b)', re.I)
kw = gold[['entry_id', 'relevant']].copy()
t = gold.text.fillna('')
base = [kw.assign(model='keyword', prompt='KW_hpv', p=t.str.contains(HPV).astype(float)),
        kw.assign(model='keyword', prompt='KW_hpv_and_vaccine',
                  p=(t.str.contains(HPV) & t.str.contains(VAX)).astype(float))]
# ensemble: mean P(Yes) over models, per prompt
ens = (S.groupby(['prompt', 'entry_id']).agg(p=('p', 'mean'), relevant=('relevant', 'first'))
         .reset_index().assign(model='ENSEMBLE'))
A = pd.concat([S, ens] + base, ignore_index=True)
low = S.groupby(['model', 'prompt']).answer_mass.mean()
print(f'{len(gold)} labelled posts: {gold.relevant.sum()} relevant, {(1 - gold.relevant).sum()} irrelevant')
if (low < .5).any(): print('WARNING low answer_mass (scores unreliable):', low[low < .5].round(2).to_dict())
def rates(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return tp / max((y == 1).sum(), 1), tn / max((y == 0).sum(), 1)

def ppv_npv(se, sp, prev=PREV):
    a, b = se * prev, (1 - sp) * (1 - prev)
    c, d = sp * (1 - prev), (1 - se) * prev
    return (a / (a + b) if a + b else np.nan), (c / (c + d) if c + d else np.nan)

def oof(y, s, rule, seeds=(42, 7, 1234)):
    """threshold picked inside training folds only, applied out of fold"""
    out = []
    for seed in seeds:
        pred = np.zeros(len(y), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(s, y):
            cand = np.unique(s[tr]); best, bv = cand[0], -9
            for c in cand:
                se, sp = rates(y[tr], (s[tr] >= c).astype(int))
                v = se + sp if rule == 'youden' else (sp if se >= .95 else -1 + se)
                if v > bv: best, bv = c, v
            pred[te] = (s[te] >= best).astype(int)
        out.append(rates(y, pred))
    return np.mean(out, axis=0)

def boot_auc(y, s, n=1000, seed=0):
    r = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])

rows = []
for (m, pr), g in A.groupby(['model', 'prompt']):
    y, s = g.relevant.to_numpy().astype(int), g.p.to_numpy(float)
    auc = roc_auc_score(y, s); lo, hi = boot_auc(y, s)
    se5, sp5 = rates(y, (s > .5).astype(int))
    seY, spY = oof(y, s, 'youden'); seH, spH = oof(y, s, 'sens95')
    ppv, npv = ppv_npv(se5, sp5)
    rows.append(dict(model=m, prompt=pr, AUC=auc, AUC_lo=lo, AUC_hi=hi,
                     sens_at_05=se5, spec_at_05=sp5, acc_at_05=(se5 + sp5) / 2,
                     sens_youden_oof=seY, spec_youden_oof=spY,
                     sens_hi_oof=seH, spec_hi_oof=spH,
                     PPV_at_05=ppv, NPV_at_05=npv))
R = pd.DataFrame(rows).sort_values('AUC', ascending=False)
R.to_csv(f'{RUN_DIR}/relevance_metrics.csv', index=False)
pd.set_option('display.width', 220)
print(R[['model', 'prompt', 'AUC', 'AUC_lo', 'AUC_hi', 'sens_at_05', 'spec_at_05',
         'sens_youden_oof', 'spec_youden_oof', 'sens_hi_oof', 'spec_hi_oof']].round(3).to_string(index=False))
print(f'\nPPV/NPV assume {PREV:.0%} of the corpus is relevant (the labelled set is balanced, so its own precision is not the corpus precision).')
print('\nmean AUC by prompt (LLM models only):')
print(R[~R.model.isin(['keyword', 'ENSEMBLE'])].groupby('prompt').AUC.mean().round(3).to_string())
os.makedirs(args.figdir, exist_ok=True)
prompts = sorted(S.prompt.unique())
f, axs = plt.subplots(1, len(prompts), figsize=(4.2 * len(prompts), 3.8), squeeze=False)
for a, pr in zip(axs[0], prompts):
    for m, g in A[A.prompt == pr].groupby('model'):
        fpr, tpr, _ = roc_curve(g.relevant, g.p)
        a.plot(fpr, tpr, lw=2.2 if m == 'ENSEMBLE' else 1.3, ls='--' if m == 'ENSEMBLE' else '-',
               label=f'{m} ({roc_auc_score(g.relevant, g.p):.2f})')
    for _, k in A[A.model == 'keyword'].groupby('prompt'):
        se, sp = rates(k.relevant.to_numpy(), k.p.to_numpy().astype(int))
        a.scatter(1 - sp, se, marker='x', c='k', zorder=5)
    a.plot([0, 1], [0, 1], c='gray', lw=.6); a.set_title(pr, fontsize=10)
    a.set_xlabel('1 - specificity'); a.set_ylabel('sensitivity'); a.legend(fontsize=7, frameon=False, loc='lower right')
    a.spines[['top', 'right']].set_visible(False)
f.suptitle('Relevance filter ROC (x = keyword baselines)', y=1.02); f.tight_layout()
f.savefig(f'{args.figdir}/relevance_roc.png', bbox_inches='tight')
print(f'\nwrote {args.figdir}/relevance_roc.png')

# errors to review with the annotator: posts most models get wrong
CHOSEN_PROMPT = args.prompt or R[~R.model.isin(['keyword', 'ENSEMBLE'])].groupby('prompt').AUC.mean().idxmax()
g = S[S.prompt == CHOSEN_PROMPT]
w = g.pivot_table(index='entry_id', columns='model', values='p')
y = gold.set_index('entry_id').relevant.reindex(w.index)
wrong = (w.gt(.5).astype(int).ne(y, axis=0)).sum(axis=1)
rev = pd.DataFrame({'relevant_gold': y, 'n_models_wrong': wrong, 'mean_p': w.mean(axis=1)}).join(w.round(2))
rev = rev.join(gold.set_index('entry_id').text).sort_values(['n_models_wrong', 'mean_p'], ascending=[False, True])
rev = rev[rev.n_models_wrong >= max(2, len(w.columns) // 2 + 1)]
rev['error'] = np.where(rev.relevant_gold == 1, 'missed relevant', 'kept irrelevant')
rev.to_csv(f'{RUN_DIR}/relevance_errors_{CHOSEN_PROMPT}.csv', encoding='utf-8-sig')
print(f'prompt {CHOSEN_PROMPT}: {len(rev)} posts that most models get wrong')
print(rev.error.value_counts().to_string())
for _, r in rev.head(10).iterrows():
    print(f"\n[{r.error}] mean P={r.mean_p:.2f}\n  {str(r.text)[:300]}")

print(f'\nwrote {RUN_DIR}/relevance_metrics.csv and {RUN_DIR}/relevance_errors_{CHOSEN_PROMPT}.csv')
