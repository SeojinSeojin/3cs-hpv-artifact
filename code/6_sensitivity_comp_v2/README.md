# Complacency sensitivity analysis (revised prompts)

Two revised complacency prompts, `M1_comp_v2` and `M2_comp_v2` (text in
`comp_v2_prompts.py`), run beside the main analysis. Nothing in the main
pipeline is changed; every output goes under `results/sensitivity_comp_v2/`
(mock runs: `results/sensitivity_comp_v2/MOCK/`).

| file | what |
|---|---|
| `comp_v2_prompts.py` | prompt text (verbatim), M2 rule `min(P(A), 1 - P(B))`, prompt sha256 |
| `comp_v2_core.py` | resumable chunk store, mock scorer, loaders, matched threshold, AUC CI |
| `run_comp_v2.py` | CLI: `labelled`, `test`, `corpus`, `--dry-run`, `--mock`, `--estimate` |
| `stage_a_labelled.sh`, `stage_b_test.sh`, `stage_c_corpus.sh` | one script per stage for the GPU server |
| `_common.sh` | shared by the stage scripts: venv, restore, per-model backup |

## On the server (from the artifact root)

```bash
bash code/6_sensitivity_comp_v2/stage_a_labelled.sh
bash code/6_sensitivity_comp_v2/stage_b_test.sh      # refuses until stage a is done
bash code/6_sensitivity_comp_v2/stage_c_corpus.sh    # refuses until stage b is done
# new session after a wipe: copy the last backup back first
RESTORE_ZIP=sensitivity_comp_v2_corpus_<stamp>.zip bash code/6_sensitivity_comp_v2/stage_c_corpus.sh
```

Each script scores one model at a time and writes a backup zip in the
artifact root after each model. Copy those off the server.

## Inputs the server needs (not in git)

Copy these with the repo every session:

```
code/6_sensitivity_comp_v2/            (this folder, not committed)
code/tools/test_set_v2.py              (untracked)
data/labels/gold_merged.csv
data/labels/coder1.xlsx  data/labels/coder2.xlsx  coder3.xlsx  coder1-2-agreement.xlsx
data/derived/hpv_all_final.csv
results/llm/predictions.csv            (M1_definition labelled scores; thresholds)
results/entries_matched.csv            (corpus IDs, subreddit, confidence predictions)
results/iaa_llm_scores_cache.csv       (main test-set scores, for the M1_definition table)
results/iaa_v2/complacency_test_set.csv     optional: cross-check of the rebuilt main Table 4
results/analysis_ensemble/mix.txt           optional: cross-check of the rebuilt main rates
results/corpus/report_*.md                  optional: timing basis for --estimate
```

## Local checks (CPU)

```bash
source env.sh
python code/6_sensitivity_comp_v2/run_comp_v2.py --dry-run [--tokenizers download]
bash code/6_sensitivity_comp_v2/stage_a_labelled.sh --mock
bash code/6_sensitivity_comp_v2/stage_b_test.sh --mock
bash code/6_sensitivity_comp_v2/stage_c_corpus.sh --mock
python code/6_sensitivity_comp_v2/run_comp_v2.py --estimate
```
