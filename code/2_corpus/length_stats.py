#!/usr/bin/env python3
"""
length_stats.py - how many posts exceed 1000 / 3000 characters, overall,
in the labelled set, and by period, entry type and subreddit. Posts over
MAX_CHARS (3000) are truncated before scoring; this shows how many are.

USAGE
  python length_stats.py --sheet data/raw/hpv_all.xlsx --gold data/labels/gold_merged.csv
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--sheet", default="data/raw/hpv_all.xlsx")
ap.add_argument("--sheet-name", default="hpv_reddit_data_all")
ap.add_argument("--gold", default="data/labels/gold_merged.csv")
args = ap.parse_args()
SHEET, SHEET_NAME, GOLD = args.sheet, args.sheet_name, args.gold
CUTS = [1000, 3000]

x = pd.read_excel(SHEET, sheet_name=SHEET_NAME)
x['entry_id'] = x['entry_id'].astype(str)
x['body'] = x['body'].fillna('').astype(str).str.strip()
irr = next(c for c in x.columns if c.strip().lower().startswith('irrelevant'))
x = x[~x[irr].astype(str).str.strip().str.lower().eq('i')]
x = x[x.body != ''].drop_duplicates('entry_id').drop_duplicates('body')
x['chars'] = x.body.str.len()
for enc in ('utf-8', 'utf-8-sig', 'cp1252', 'mac-roman', 'latin-1'):
    try: g = pd.read_csv(GOLD, encoding=enc); break
    except UnicodeDecodeError: pass
x['in_gold'] = x.entry_id.isin(set(g.entry_id.astype(str)))

def summary(d, name):
    print(f'\n=== {name}: {len(d)} posts ===')
    q = d.chars.quantile([.5, .75, .9, .95, .99]).round(0).astype(int)
    print('chars  median {} | 75% {} | 90% {} | 95% {} | 99% {} | max {}'.format(*q, d.chars.max()))
    for c in CUTS:
        n = (d.chars > c).sum()
        print(f'  > {c} chars: {n} ({n / len(d):.1%})')
    over = d[d.chars > 3000]
    if len(over):
        lost = (over.chars - 3000).sum() / over.chars.sum()
        print(f'  in posts > 3000, the cut drops {lost:.0%} of their text on average')

summary(x, 'corpus (after i / empty / duplicate filter)')
summary(x[x.in_gold], 'labelled set (gold_merged)')
summary(x[~x.in_gold], 'corpus minus gold')

def table(col, top=None):
    t = x.groupby(col).agg(n=('chars', 'size'),
                           **{f'>{c}': ('chars', lambda s, c=c: (s > c).mean()) for c in CUTS})
    t = t.sort_values('n', ascending=False)
    if top: t = t.head(top)
    for c in CUTS: t[f'>{c}'] = (t[f'>{c}'] * 100).round(1).astype(str) + '%'
    print(f'\n--- share of long posts by {col} ---'); print(t.to_string())

table('Pandemic')
table('entry_type')
table('subreddit', top=12)
