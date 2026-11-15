# sourced by stage_*.sh - not run directly.
#
# Environment (all optional):
#   RESTORE_ZIP=path.zip   unzip a previous backup first (never overwrites
#                          files already here), so scoring resumes where the
#                          last session stopped
#   PY=python              interpreter; default .venv-llm/bin/python
#   SKIP_SETUP=1           do not run ./setup.sh when .venv-llm is missing
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source env.sh

OUT=results/sensitivity_comp_v2
RUN="code/6_sensitivity_comp_v2/run_comp_v2.py"
MODELS="microsoft/Phi-4-mini-instruct google/gemma-4-E4B-it Qwen/Qwen3.5-9B openai/gpt-oss-20b"

MOCK=0
for x in "$@"; do [[ "$x" == "--mock" ]] && MOCK=1; done

if [[ -n "${RESTORE_ZIP:-}" ]]; then
  echo ">> restoring $RESTORE_ZIP (existing files kept)"
  if [[ "$RESTORE_ZIP" == *.zip ]]; then unzip -n -q "$RESTORE_ZIP"; else tar -xzkf "$RESTORE_ZIP"; fi
fi

if [[ -z "${PY:-}" ]]; then
  if [[ $MOCK == 0 && ! -x .venv-llm/bin/python && -z "${SKIP_SETUP:-}" ]]; then
    echo ">> .venv-llm missing (wiped server?): running ./setup.sh"
    ./setup.sh
  fi
  PY=$( [[ -x .venv-llm/bin/python ]] && echo .venv-llm/bin/python || echo python )
fi

# required inputs (untracked in git; copy them to the server every session)
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "MISSING input: $f" >&2; exit 2; }; done; }

backup() {
  # zip results/sensitivity_comp_v2 (MOCK excluded) into the repo root
  [[ $MOCK == 1 ]] && return 0
  local stamp; stamp=$(date +%Y%m%d_%H%M%S)
  if command -v zip >/dev/null; then
    local f="sensitivity_comp_v2_${1}_${stamp}.zip"
    zip -r -q "$f" "$OUT" -x "$OUT/MOCK/*"
  else
    local f="sensitivity_comp_v2_${1}_${stamp}.tar.gz"
    tar --exclude="$OUT/MOCK" -czf "$f" "$OUT"
  fi
  echo ">> backup written: $f  ($(du -h "$f" | cut -f1)) - copy it off the server"
}

backup_help() {
  cat <<EOF

To back up by hand (from the artifact root):
  zip -r sensitivity_comp_v2_\$(date +%Y%m%d_%H%M).zip $OUT -x '$OUT/MOCK/*'
  # or, without zip:
  tar --exclude=$OUT/MOCK -czf sensitivity_comp_v2_\$(date +%Y%m%d_%H%M).tar.gz $OUT
To resume in a new session, copy the archive back and run:
  RESTORE_ZIP=<archive> bash $0
EOF
}

# score one model at a time and back up after each, so a session that hits
# the time limit loses at most one model's unfinished chunk
run_stage() {
  local stage=$1; shift
  for m in $MODELS; do
    echo; echo "=== $stage: $m ==="
    $PY $RUN "$stage" --score-only --models "$m" "$@"
    backup "$stage"
  done
  echo; echo "=== $stage: analysis ==="
  $PY $RUN "$stage" --analyze-only "$@"
  backup "$stage"
  backup_help
}
