#!/usr/bin/env bash
# Stage a: labelled set (development check). GPU.
#   bash code/6_sensitivity_comp_v2/stage_a_labelled.sh            # real run
#   RESTORE_ZIP=backup.zip bash code/6_sensitivity_comp_v2/stage_a_labelled.sh
#   bash code/6_sensitivity_comp_v2/stage_a_labelled.sh --mock     # CPU check
source "$(dirname "$0")/_common.sh" "$@"
need data/labels/gold_merged.csv results/llm/predictions.csv
run_stage labelled "$@"
