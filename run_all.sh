#!/usr/bin/env bash
# Full pipeline. Run everything:   ./run_all.sh
# Run some steps only:             ./run_all.sh 4 5
# Steps 1-4 need a GPU; step 5 does not.
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
# the venv from ./setup.sh if it exists, else whatever python is on PATH
PY="${PY:-$( [[ -x .venv-llm/bin/python ]] && echo .venv-llm/bin/python || echo python )}"

RAW=data/raw/hpv_all.xlsx
GOLD3C=data/labels/gold_merged.csv           # 3Cs gold, 542 posts
RELGOLD=data/labels/relevance_gold_v5.csv    # relevance gold, 100 / 100
FINAL=data/derived/hpv_all_final.csv
R=results
MODELS="microsoft/Phi-4-mini-instruct google/gemma-4-E4B-it Qwen/Qwen3.5-9B openai/gpt-oss-20b"
HPV_SUBS="HPV PreCervicalCancer Warts"       # HPV-dedicated: kept without the model filter
STEPS="${*:-1 2 3 4 5}"
want() { [[ " $STEPS " == *" $1 "* ]]; }
say() { echo; echo "=== $* ==="; }
mkdir -p $R/analysis $R/corpus

if want 1; then
  say "1. relevance filter: accuracy on the labelled set"
  $PY code/1_relevance/run_relevance.py --gold $RELGOLD --sheet $RAW --outdir $R/relevance/labelled --models $MODELS
  $PY code/1_relevance/relevance_report.py --rundirs $R/relevance/labelled --out $R/relevance/relevance_report.md
fi

if want 2; then
  say "2. final corpus: study period + relevance"
  $PY code/2_corpus/build_final.py list  --sheet $RAW --gold3c $GOLD3C --labels $RELGOLD --keep-subs $HPV_SUBS --out $FINAL
  $PY code/1_relevance/run_relevance.py --corpus data/derived/to_judge.csv --sheet $RAW --outdir $R/relevance/corpus --models $MODELS
  $PY code/2_corpus/build_final.py build --sheet $RAW --gold3c $GOLD3C --labels $RELGOLD --keep-subs $HPV_SUBS --out $FINAL \
         --labelled-run $R/relevance/labelled --corpus-run $R/relevance/corpus
  $PY code/2_corpus/length_stats.py --sheet $RAW --gold $GOLD3C | tee $R/length_stats.txt
fi

if want 3; then
  say "3. 3Cs classifier on the labelled set (M1_definition is the main method)"
  # As './run.sh llm' in the original launcher (archive/run.sh), minus convenience.
  $PY code/common/run_hesitancy.py $GOLD3C --outdir $R/llm --modes llm \
         --methods M1_naive M1_definition M2_facets --axes confidence complacency \
         --llm-models default --llm-batch-size 8 --bootstrap 2000
  $PY code/3_classifier/power.py --n 261 | tee $R/power.txt
fi

if want 4; then
  say "4. score the final corpus (gold posts keep their human labels)"
  for m in $MODELS; do
    s=${m##*/}
    $PY code/4_scoring/run_full_corpus.py --sheet $FINAL --gold $GOLD3C --results $R/llm/results.csv \
           --model $m --exclude-gold --out $R/corpus/corpus_$s.csv --report $R/corpus/report_$s.md
  done
  $PY code/4_scoring/prevalence.py --preds $R/llm/predictions.csv --corpus-glob "$R/corpus/corpus_*.csv" \
         --out $R/prevalence_comparison.csv
fi

if want 5; then
  say "5. analysis (CPU only)"
  E=$R/entries_matched.csv
  $PY code/5_analysis/build_entries.py --sheet $RAW --gold $GOLD3C --final $FINAL --corpus-glob "$R/corpus/corpus_*.csv" --out $R/entries.csv
  $PY code/5_analysis/apply_matched_threshold.py --entries $R/entries.csv --preds $R/llm/predictions.csv --out $E
  # every analysis twice: all four models + ENSEMBLE, and ENSEMBLE alone
  for set in all ensemble; do
    if [[ $set == all ]]; then IN=$E; A=$R/analysis; F=$R/figs
    else IN=${E%.csv}_ensemble.csv; A=$R/analysis_ensemble; F=$R/figs_ensemble; fi
    mkdir -p $A $F
    $PY code/5_analysis/analysis_mix.py      --entries $IN | tee $A/mix.txt
    $PY code/5_analysis/analysis_groups.py   --entries $IN | tee $A/groups.txt
    $PY code/5_analysis/analysis_ts.py       --entries $IN --out $A/monthly.csv | tee $A/ts.txt
    $PY code/5_analysis/analysis_threads.py  --entries $IN | tee $A/threads.txt
    $PY code/5_analysis/analysis_threadnull.py --entries $IN --reps 200 | tee $A/threadnull.txt
    $PY code/5_analysis/analysis_thread_overlap.py --entries $IN --sheet $RAW --out $A/thread_overlap.csv --figdir $F
    for o in hesitant pred_confidence pred_complacency; do
      $PY code/5_analysis/make_figures.py --entries $IN --outcome $o --figdir $F
    done
  done
fi
echo; echo "done: $STEPS"