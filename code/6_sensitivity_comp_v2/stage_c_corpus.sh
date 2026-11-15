#!/usr/bin/env bash
# Stage c: corpus (7,145 model-classified entries). GPU. Refuses unless
# stages a and b finished with the same prompts.
source "$(dirname "$0")/_common.sh" "$@"
need data/derived/hpv_all_final.csv data/labels/gold_merged.csv results/entries_matched.csv
[[ -f "$OUT/test/DONE.json" || $MOCK == 1 ]] || { echo "REFUSED: run stage_b_test.sh first ($OUT/test/DONE.json missing)"; exit 3; }
run_stage corpus "$@"
