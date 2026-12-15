#!/usr/bin/env bash
# Full pipeline. Run everything:   ./run_all.sh
# Run some steps only:             ./run_all.sh 4 5
# Steps 1-4 need a GPU; step 5 does not.
# Rerun into a separate folder without touching the paper's outputs:
#   R=results_rerun DERIVED=data/derived_rerun ./run_all.sh 1 2 3 4
# Each step's wall time goes to $R/timing.tsv.
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
# the venv from ./setup.sh if it exists, else whatever python is on PATH
PY="${PY:-$( [[ -x .venv-llm/bin/python ]] && echo .venv-llm/bin/python || echo python )}"

RAW=data/raw/hpv_all.xlsx
GOLD3C=data/labels/gold_merged.csv           # labelled set, 542 entries (first author)
RELGOLD=data/labels/relevance_gold_v5.csv    # relevance validation set, 100 / 100
CODERS="data/labels/coder1.xlsx data/labels/coder2.xlsx"   # held-out test set, 100 entries
DERIVED=${DERIVED:-data/derived}
FINAL=$DERIVED/hpv_all_final.csv
R=${R:-results}
MODELS="microsoft/Phi-4-mini-instruct google/gemma-4-E4B-it Qwen/Qwen3.5-9B openai/gpt-oss-20b"
HPV_SUBS="HPV PreCervicalCancer Warts"       # HPV-dedicated: kept without the model filter
STEPS="${*:-1 2 3 4 5}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo; echo "=== $* ==="; }
mkdir -p $R/analysis $R/corpus $R/iaa $DERIVED
# timed LABEL CMD...: run CMD, append LABEL, seconds and GPU to $R/timing.tsv
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ -f $R/timing.tsv ]] || printf 'step\tseconds\tgpu\tfinished\n' > $R/timing.tsv
timed() { local l=$1 t0=$SECONDS; shift; "$@"; printf '%s\t%s\t%s\t%s\n' "$l" $((SECONDS-t0)) "${GPU:-none}" "$(date '+%F %T')" >> $R/timing.tsv; }

if want 1; then
  say "1. relevance filter on the validation set (S1 Table)"
  timed relevance_validation $PY code/1_relevance/run_relevance.py --gold $RELGOLD --sheet $RAW --outdir $R/relevance/labelled --models $MODELS
  $PY code/1_relevance/relevance_report.py --rundirs $R/relevance/labelled --out $R/relevance/relevance_report.md
fi

if want 2; then
  say "2. final corpus: study period + relevance filter (Fig 1, Table 2)"
  $PY code/2_corpus/build_final.py list  --sheet $RAW --gold3c $GOLD3C --labels $RELGOLD --keep-subs $HPV_SUBS --out $FINAL
  timed relevance_corpus $PY code/1_relevance/run_relevance.py --corpus $DERIVED/to_judge.csv --sheet $RAW --outdir $R/relevance/corpus --models $MODELS
  $PY code/2_corpus/build_final.py build --sheet $RAW --gold3c $GOLD3C --labels $RELGOLD --keep-subs $HPV_SUBS --out $FINAL \
         --labelled-run $R/relevance/labelled --corpus-run $R/relevance/corpus
  $PY code/2_corpus/length_stats.py --sheet $RAW --gold $GOLD3C | tee $R/length_stats.txt
fi

if want 3; then
  say "3a. classifier on the labelled set: naive, definition (main) and facet prompts (Table 3, S2 Table)"
  timed labelled_set $PY code/common/run_hesitancy.py $GOLD3C --outdir $R/llm --modes llm \
         --methods M1_naive M1_definition M2_facets --axes confidence complacency \
         --llm-models default --llm-batch-size 8 --bootstrap 2000
  say "3b. held-out test set, thresholds fixed on the labelled set (Table 4)"
  timed test_set $PY code/tools/iaa_agreement.py --coders $CODERS --score --preds $R/llm/predictions.csv \
         --cache $R/iaa_llm_scores_cache.csv --outdir $R/iaa | tee $R/iaa/test_set.txt
fi

if want 4; then
  say "4. score the final corpus (labelled entries keep their human labels)"
  for m in $MODELS; do
    s=${m##*/}
    timed corpus_$s $PY code/4_scoring/run_full_corpus.py --sheet $FINAL --gold $GOLD3C --results $R/llm/results.csv \
           --model $m --exclude-gold --out $R/corpus/corpus_$s.csv --report $R/corpus/report_$s.md
  done
fi

if want 5; then
  say "5. analysis (CPU only)"
  E=$R/entries_matched.csv
  $PY code/5_analysis/build_entries.py --sheet $RAW --gold $GOLD3C --final $FINAL --corpus-glob "$R/corpus/corpus_*.csv" --out $R/entries.csv
  $PY code/5_analysis/apply_matched_threshold.py --entries $R/entries.csv --preds $R/llm/predictions.csv --out $E
  # every analysis twice: all four models + ENSEMBLE (S4/S5 Tables), and ENSEMBLE alone (main text)
  for set in all ensemble; do
    if [[ $set == all ]]; then IN=$E; A=$R/analysis; F=$R/figs
    else IN=${E%.csv}_ensemble.csv; A=$R/analysis_ensemble; F=$R/figs_ensemble; fi
    mkdir -p $A $F
    $PY code/5_analysis/analysis_mix.py      --entries $IN | tee $A/mix.txt          # period rates, standardization
    $PY code/5_analysis/analysis_groups.py   --entries $IN | tee $A/groups.txt       # community type (Fig 4)
    $PY code/5_analysis/analysis_ts.py       --entries $IN --out $A/monthly.csv | tee $A/ts.txt   # interrupted time series (Fig 3)
    $PY code/5_analysis/analysis_threads.py  --entries $IN | tee $A/threads.txt      # parent-reply model
    $PY code/5_analysis/analysis_threadnull.py --entries $IN --reps 200 | tee $A/threadnull.txt  # shuffled baseline (Fig 5)
    $PY code/5_analysis/analysis_thread_overlap.py --entries $IN --sheet $RAW --out $A/thread_overlap.csv --figdir $F --reps 500
    for o in hesitant pred_confidence pred_complacency; do
      $PY code/5_analysis/make_figures.py --entries $IN --outcome $o --figdir $F   # Figs 2-5, S1/S2 Figs (300 dpi TIFF + PNG)
    done
  done
  # these need the individual models, so they run on the all-model file only
  $PY code/5_analysis/rates_by_model.py   --entries $E --out $R/analysis/rates_by_model.csv | tee $R/analysis/rates_by_model.txt   # S4 Table
  $PY code/5_analysis/model_agreement.py  --entries $E --outdir $R/analysis | tee $R/analysis/model_agreement.txt          # Table 5, S3 Table
  $PY code/5_analysis/coder_thresholds.py --entries $E --thresholds ${E%.csv}_thresholds.csv --coders $CODERS \
         --out $R/analysis/coder_thresholds.csv | tee $R/analysis/coder_thresholds.txt                                    # Table 6, S6 Table
fi
echo; echo "done: $STEPS"
