#!/usr/bin/env python3
"""
draw_iaa_batch.py - blind batch for inter-annotator agreement.

Draws unlabelled posts from hpv_all_final.csv, giving more of the batch to
subreddit x period cells the 3Cs gold set under-covers (relative to the
final data), with an optional extra weight on the Covid period and a length
cap. Writes a blind sheet in the original labelling layout and a manifest.

USAGE
  python draw_iaa_batch.py --final data/derived/hpv_all_final.csv \
      --gold data/labels/gold_merged.csv --exclude data/labels/relevance_gold_v5.csv
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--final", default="data/derived/hpv_all_final.csv")
ap.add_argument("--gold", default="data/labels/gold_merged.csv")
ap.add_argument("--sheet", default="data/raw/hpv_all.xlsx", help="for the label column headers")
ap.add_argument("--exclude", nargs="*", default=["data/labels/relevance_gold_v5.csv"],
                help="files of posts already labelled or sent")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=20261102)
ap.add_argument("--max-len", type=int, default=1000)
ap.add_argument("--covid-weight", type=float, default=1.5)
ap.add_argument("--out", default="results/iaa_batch.xlsx")
args = ap.parse_args()
FINAL, GOLD, EXCLUDE, N, SEED = args.final, args.gold, args.exclude, args.n, args.seed
MAX_LEN, COVID_WEIGHT, OUT = args.max_len, args.covid_weight, args.out

def read_any(p):
    for enc in ('utf-8', 'utf-8-sig', 'cp1252', 'mac-roman', 'latin-1'):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except UnicodeDecodeError: pass

f = read_any(FINAL); f['entry_id'] = f.entry_id.astype(str)
g = set(read_any(GOLD).entry_id.astype(str))
done = set(g)
for p in EXCLUDE:
    if os.path.exists(p): done |= set(read_any(p).entry_id.astype(str))
gold = f[f.entry_id.isin(g)]
pool = f[~f.entry_id.isin(done)].copy()
if MAX_LEN: pool = pool[pool.body.astype(str).str.len() < MAX_LEN]
print(f'final {len(f)}, gold in final {len(gold)}, unlabelled pool {len(pool)}')

# cells = subreddit x period; small subreddits pooled so cells are not tiny
top = f.subreddit.value_counts(); top = set(top[top >= 100].index)
cell = lambda d: d.subreddit.where(d.subreddit.isin(top), 'other') + ' | ' + d.period
f['cell'], gold_c, pool['cell'] = cell(f), cell(gold), cell(pool)

# give each cell the labels it is missing relative to the final data's mix
target = f.cell.value_counts(normalize=True) * (len(gold) + N)
have = gold_c.value_counts().reindex(target.index, fill_value=0)
gap = (target - have).clip(lower=0)
gap[gap.index.str.split(' | ', regex=False).str[1] == 'Covid'] *= COVID_WEIGHT
avail = pool.cell.value_counts().reindex(target.index, fill_value=0)
gap = np.minimum(gap, avail)
alloc = np.floor(gap / gap.sum() * N).astype(int)
for c in (gap / gap.sum() * N - alloc).sort_values(ascending=False).index:  # round up to N
    if alloc.sum() >= N: break
    if alloc[c] < avail[c]: alloc[c] += 1

rng = np.random.default_rng(SEED)
draw = pd.concat([pool[pool.cell == c].sample(n=int(k), random_state=int(rng.integers(1 << 31)))
                  for c, k in alloc.items() if k > 0])
draw = draw.sample(frac=1, random_state=SEED)

# blind sheet in the same layout as the original labelling sheet
x_cols = pd.read_excel(args.sheet, sheet_name='hpv_reddit_data_all', nrows=0).columns
label_cols = [c for c in x_cols if any(k in c.lower() for k in
              ('irrelevant', 'positve', 'positive', 'explicit', 'confidence', 'complacency', 'convenience'))]
sheet = draw[['entry_id', 'subreddit', 'body']].copy()
for c in label_cols: sheet[c] = ''
with pd.ExcelWriter(OUT, engine='openpyxl') as xw:
    sheet.to_excel(xw, sheet_name='label', index=False)
    from openpyxl.styles import Alignment
    ws = xw.sheets['label']; ws.column_dimensions['C'].width = 90
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical='top')
draw[['entry_id', 'subreddit', 'period', 'cell']].to_csv(OUT.replace('.xlsx', '_manifest.csv'), index=False)

cmp = pd.DataFrame({'final_share': f.cell.value_counts(normalize=True),
                    'gold_share': gold_c.value_counts(normalize=True),
                    'drawn': draw.cell.value_counts()}).fillna(0)
cmp['gold_share'] = cmp.gold_share.round(3); cmp['final_share'] = cmp.final_share.round(3)
print(cmp.sort_values('final_share', ascending=False).astype({'drawn': int}).head(20).to_string())
print(f'\nby period: {draw.period.value_counts().to_dict()}')
print(f'wrote {OUT} ({len(draw)} posts, blind) and the manifest (keep, do not send)')
