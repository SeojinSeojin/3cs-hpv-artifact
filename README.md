# HPV vaccine hesitancy on Reddit: WHO 3Cs with open-weight LLMs

Classifies Reddit posts and comments on Confidence and Complacency (WHO 3Cs) with four
open-weight LLMs, then measures change across Pre-Covid, Covid and Post-Covid.

## Setup

```bash
./setup.sh        # .venv-llm with the exact versions in requirements-llm.lock.txt
source env.sh
```

`setup.sh` uses a uv-managed Python if the system one lacks `Python.h` (triton needs it for
gpt-oss), and pins transformers 5.22.1 with kernels 0.17.2, the pair gpt-oss MXFP4 works with.
`requirements.txt` is the loose version for other setups.

## Run

```bash
./run_all.sh          # everything
./run_all.sh 5        # analysis only (CPU)
```

| step | what | GPU |
|---|---|---|
| 1 | relevance filter accuracy on the labelled set | yes |
| 2 | final corpus: study period + relevance filter | yes |
| 3 | 3Cs classifier on the labelled set | yes |
| 4 | score the final corpus, prevalence | yes |
| 5 | composition, trend, community type, thread analyses, figures | no |

## Layout

```
data/raw/         hpv_all.xlsx (not distributed, see data/README.md)
data/labels/      gold_merged.csv (3Cs), relevance_gold_v5.csv (relevance)
data/derived/     hpv_all_final.csv and side files (generated)
code/0_collect/   Reddit scraper (record only; a new run gives a different corpus)
code/common/      shared modules (models, prompts, scorer)
code/1_relevance/ relevance filter
code/2_corpus/    final corpus
code/3_classifier/ labelled-set experiments; supplementary/ = prompt-structure analyses
code/4_scoring/   corpus scoring, prevalence
code/5_analysis/  analyses and figures
code/tools/       annotation batches
notebooks/        Colab version of step 5
archive/          superseded; run.sh = original launcher (flat layout, also has the CoT arm)
results/          outputs (generated)
```

## Decisions

- Relevant = about HPV in any way (infection, testing, warts, cancer, vaccine). Posts in
  HPV-dedicated subreddits (HPV, PreCervicalCancer, Warts) are kept by rule; elsewhere the
  4-model mean decides, threshold set to keep 95% of relevant posts on the labelled set.
- Study period by date: Pre_Covid 2018-01-01..2020-01-31, Covid 2020-02-01..2023-05-05,
  Post_Covid 2023-05-06..2024-12-31.
- Zero-shot M1_definition prompt; all four models reported.
- Texts truncated at 3000 characters (3.3% of posts).
- Matched thresholds (predicted positive rate = true rate on the labelled set) for prevalence.
- Convenience is scored (as in the original runs) but not analysed (17 minority-class items).
- CoT / M3_rubric (appendix): `archive/run.sh cot`, needs the flat layout or PYTHONPATH from env.sh.
- Gold posts are not scored (`--exclude-gold`).
