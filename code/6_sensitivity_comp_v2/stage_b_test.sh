#!/usr/bin/env bash
# Stage b: test set (final, run once). GPU. Refuses unless stage a finished
# with the same prompts; logs the prompt text + sha256 in test/prompts_used.json.
source "$(dirname "$0")/_common.sh" "$@"
need data/labels/coder1.xlsx data/labels/coder2.xlsx coder3.xlsx coder1-2-agreement.xlsx
[[ -f "$OUT/labelled/DONE.json" || $MOCK == 1 ]] || { echo "REFUSED: run stage_a_labelled.sh first ($OUT/labelled/DONE.json missing)"; exit 3; }
run_stage test "$@"
