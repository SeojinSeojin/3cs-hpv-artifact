#!/usr/bin/env bash
# run.sh — HPV vaccine-hesitancy experiment launcher (Ubuntu + tmux)
#
#   ./run.sh doctor                diagnose the environment, change nothing
#   ./run.sh setup                 create the encoder venv (.venv, tf<5)
#   ./run.sh setup-llm             create the LLM venv (.venv-llm, tf>=5.5)
#   ./run.sh check                 preflight every model repo: exists? gated?
#   ./run.sh smoke  data.csv       30 posts, 1 small model, foreground
#   ./run.sh nli    data.csv       full encoder NLI + ABSA sweep
#   ./run.sh probe  data.csv       what each LLM emits at the answer position
#   ./run.sh llm    data.csv       generative LLM arm (zero-shot, no reasoning)
#   ./run.sh exemplars data.csv    export a rationale worksheet for an expert
#   ./run.sh checkex [file]        validate the worksheet (GOLD=gold.csv to
#                                  also check every source_row resolves)
#   ./run.sh explainex gold.csv [ex.csv] show sheet value vs gold value per row
#   ./run.sh repairex gold.csv [ex.csv] re-derive source_row from post_text
#   ./run.sh candidates AXIS gold.csv   list valid source_rows for an axis
#   ./run.sh corrections [ex.csv]  build a label-correction sheet
#   ./run.sh corrections --apply gold.csv corrections.csv [out.csv]
#   ./run.sh cot    data.csv       few-shot + reasoning + M3 rubric arm
#                                  EXEMPLARS=1  use exemplars.csv
#                                  AXES="confidence complacency"  subset of axes
#                                  METHODS="M1_naive M3_rubric"   subset of arms
#   ./run.sh all    data.csv       nli then llm, sequentially
#   ./run.sh analyze [results/nli] count-matched reanalysis (no GPU)
#   ./run.sh errors  [results/nli] M1-vs-M2 disagreement examples (no GPU)
#   ./run.sh aggregate [results/llm] OR vs k-of-n vs logreg (no GPU)
#   ./run.sh ensemble [results/nli] combine models/methods from cache (no GPU)
#   ./run.sh power   [--n N ...]   detectable effect size, multiplicity, ceiling
#   ./run.sh logs [n]              tail the most recent log
#   ./run.sh attach / status / kill
#
# Every path below is absolute and resolved from THIS SCRIPT's location, so it
# works no matter what directory you or tmux happen to start in. That was a
# real bug: a relative .venv/bin/python silently fails the moment tmux opens a
# window somewhere else.
#
# You do not need to run setup by hand. Any command that needs the venv builds
# it first.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

SESSION="${SESSION:-hesitancy}"
VENV="${VENV:-$HERE/.venv}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
REQ="$HERE/requirements.txt"

# The LLM arm needs transformers 5.x (Gemma 4 = gemma4, Qwen3.5 = qwen3_5);
# the encoder arm is pinned <5.0 because 5.x silently degraded DeBERTa. Those
# cannot share a venv, so there are two. use_llm_env() switches to the second.
VENV_LLM="${VENV_LLM:-$HERE/.venv-llm}"
use_llm_env() {
  VENV="$VENV_LLM"
  PY="$VENV/bin/python"
  PIP="$VENV/bin/pip"
  REQ="$HERE/requirements-llm.lock.txt"   # exact versions; see ../setup.sh
  STAMP_OK="$VENV/.setup_complete"
}
OUTROOT="${OUTROOT:-$HERE/results}"
LOGDIR="$HERE/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

NLI_MODELS=(
  "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
  "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
  "tasksource/deberta-base-long-nli"
)
# Sweep name, not a model list. See models.py: small / default / large.
LLM_SWEEP="${LLM_SWEEP:-default}"

mkdir -p "$LOGDIR"
die() { echo "ERROR: $*" >&2; exit 1; }

need_csv() {
  [[ -n "${1:-}" ]] || die "pass the gold CSV, e.g. ./run.sh nli data/gold.csv"
  [[ -f "$1" ]] || die "no such file: $1"
}
# tmux may start elsewhere, so hand the child an absolute CSV path.
abspath() { cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd)" "$(basename "$1")"; }

# ---------------------------------------------------------------- environment
STAMP_OK="$VENV/.setup_complete"

install_all() {
  command -v python3 >/dev/null || die "python3 not found"
  # A background setup in tmux returns control immediately, so it is easy to
  # fire a second command that starts its OWN install into the same venv.
  # Two pips writing one site-packages corrupts it. Serialise with a lock.
  local lock="$VENV.setup.lock"
  if ! command -v flock >/dev/null; then
    echo ">> flock unavailable, skipping concurrency guard"
  else
  exec 9>"$lock"
  if ! flock -n 9; then
    die "another setup is already running (see ./run.sh status). Wait for it, \
or remove $lock if you are sure it is stale."
  fi
  fi
  local pyver
  pyver="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

  # A venv dir can exist but be broken (created before python3-venv/ensurepip
  # was installed, so it has no pip). Testing -d alone would silently skip
  # recreating it, so test for the pip binary and wipe if missing.
  if [[ ! -x "$PIP" ]]; then
    if [[ -d "$VENV" ]]; then
      echo ">> $VENV exists but has no pip (failed earlier setup) — recreating"
      rm -rf "$VENV"
    fi
    if python3 -c 'import os,sys,sysconfig; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"],"Python.h")) else 1)'; then
      python3 -m venv "$VENV" \
        || die "venv creation failed — sudo apt install python${pyver}-venv"
    else
      # triton (gpt-oss) compiles against Python.h; no sudo needed with uv
      echo ">> system python has no Python.h; creating $VENV with uv-managed Python 3.12"
      command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
      uv venv "$VENV" --python 3.12 --seed
    fi
  fi
  [[ -x "$PIP" ]] \
    || die "venv has no pip — sudo apt install python${pyver}-venv, then rm -rf $VENV"

  "$PIP" install --upgrade pip wheel setuptools
  # the lock pins torch itself; only the unpinned requirements need the index
  if [[ "$REQ" != *lock* ]] && ! "$PY" -c "import torch" 2>/dev/null; then
    echo ">> installing torch from $TORCH_INDEX"
    echo "   (CPU-only box? TORCH_INDEX=https://download.pytorch.org/whl/cpu ./run.sh setup)"
    "$PIP" install torch --index-url "$TORCH_INDEX"
  fi
  echo ">> installing $REQ into $VENV"
  "$PIP" install -r "$REQ"

  echo
  echo ">> verifying every import the experiment actually uses"
  "$PY" - <<'EOF'
import importlib, sys
need = ["torch", "transformers", "tokenizers", "numpy", "pandas",
        "sklearn", "scipy", "sentencepiece", "huggingface_hub",
        "kernels", "ftfy", "openpyxl", "statsmodels", "matplotlib"]
bad = []
for m in need:
    try:
        importlib.import_module(m)
        print(f"  ok   {m}")
    except Exception as e:
        bad.append(m); print(f"  FAIL {m}: {e}")
if bad:
    print("\nmissing:", ", ".join(bad)); sys.exit(1)
import torch
print(f"\ntorch {torch.__version__}   cuda {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  gpu{i}: {p.name}  {p.total_memory/1e9:.0f} GB")
else:
    print("  no GPU visible — encoder NLI still works, just slower")
EOF
  date -Iseconds > "$STAMP_OK"
  echo
  echo "setup complete. stamp: $STAMP_OK"
}

# Build the venv on demand so no command ever fails for want of setup.
ensure_env() {
  if [[ -f "$STAMP_OK" ]] && [[ -x "$PY" ]] \
     && "$PY" -c "import torch, transformers" 2>/dev/null; then
    return 0
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null \
     && tmux list-windows -t "$SESSION" -F '#W' 2>/dev/null | grep -qx setup; then
    die "setup is still running in tmux (./run.sh attach). Wait for it to \
finish, then re-run this command."
  fi
  echo ">> environment incomplete — installing first"
  install_all
}

JOBDIR="$HERE/.jobs"
mkdir -p "$JOBDIR"

in_tmux() {
  local name="$1"; shift
  local log="$LOGDIR/${name}_${STAMP}.log"
  local job="$JOBDIR/${name}_${STAMP}.sh"

  # FORCE_FG=1 runs here instead of detaching, and does not return until the
  # job is done. Scripts that chain several runs need that: the tmux path
  # returns immediately, so a loop over models would start all of them at
  # once and they would fight over the same GPU.
  if [[ "${FORCE_FG:-0}" == "1" ]]; then
    mkdir -p "$LOGDIR"
    echo ">> $name (foreground); log: $log"
    ( cd "$HERE" && eval "$*" ) 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
  fi

  command -v tmux >/dev/null || die "tmux not installed: sudo apt install tmux"

  # tmux runs a shell-command through /bin/sh, which on Ubuntu is dash. dash
  # rejects BOTH `set -o pipefail` and `read -n 1`, so an inline command died
  # instantly and took the whole session with it — the window vanished before
  # anything could run. Write a real bash script and have tmux invoke bash on
  # it explicitly, so nothing depends on what /bin/sh happens to be.
  cat > "$job" <<JOBEOF
#!/usr/bin/env bash
set -o pipefail
cd '$HERE'
$* 2>&1 | tee '$log'
status=\${PIPESTATUS[0]}
echo
if [ "\$status" -eq 0 ]; then
  echo "=== $name finished OK ==="
else
  echo "=== $name FAILED (exit \$status) — see $log ==="
fi
echo "window stays open; press any key to close"
read -r -n 1 -s
exit "\$status"
JOBEOF
  chmod +x "$job"

  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-window -t "$SESSION" -n "$name" "bash '$job'"
  else
    tmux new-session -d -s "$SESSION" -n "$name" "bash '$job'"
  fi

  # Keep the pane visible even if the command dies instantly. Without this a
  # fast crash closes the window, the session disappears, and `attach` just
  # says "no sessions" with no clue why.
  tmux set-option -t "$SESSION" -w remain-on-exit on 2>/dev/null || true

  # Confirm the launch actually survived. If the session is already gone the
  # command failed before it could even start, so show the reason now rather
  # than leaving it to be discovered later.
  sleep 1
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo
    echo "!! the tmux session died immediately after launch."
    echo "   job script: $job"
    if [[ -s "$log" ]]; then
      echo "   --- last lines of $log ---"
      tail -n 25 "$log" | sed 's/^/   /'
    else
      echo "   the log is empty, so the job never began. Try running it"
      echo "   directly to see the error:"
      echo "       bash '$job'"
    fi
    return 1
  fi

  echo "started '$name' in tmux session '$SESSION'"
  echo "  log:    $log"
  echo "  attach: tmux attach -t $SESSION      (detach: Ctrl-b then d)"
  echo "  follow: tail -f $log"
  echo "  if it exits, the pane stays open so you can read the error"
}

case "${1:-help}" in

doctor)
  echo "script dir     $HERE"
  echo "venv           $VENV"
  command -v python3 >/dev/null \
    && echo "system python3 $(python3 -V 2>&1)" || echo "system python3 MISSING"
  python3 -c "import venv" 2>/dev/null \
    && echo "venv module    ok" || echo "venv module    MISSING (sudo apt install python3-venv)"
  command -v tmux >/dev/null \
    && echo "tmux           $(tmux -V)" || echo "tmux           MISSING (sudo apt install tmux)"
  if [[ -x "$PY" ]]; then
    echo "venv python    $("$PY" -V 2>&1)"
    "$PY" - <<'EOF'
import importlib
for m in ["torch","transformers","numpy","pandas","sklearn","scipy",
          "sentencepiece","huggingface_hub"]:
    try:
        importlib.import_module(m); print(f"  ok   {m}")
    except Exception as e:
        print(f"  MISS {m}  ({type(e).__name__})")
try:
    import torch; print(f"  cuda {torch.cuda.is_available()}")
except Exception: pass
EOF
  else
    echo "venv python    NOT BUILT — run ./run.sh setup"
  fi
  [[ -f "$STAMP_OK" ]] \
    && echo "setup stamp    $(cat "$STAMP_OK")" \
    || echo "setup stamp    ABSENT — setup never completed successfully"
  echo
  echo "llm venv       $VENV_LLM"
  if [[ -x "$VENV_LLM/bin/python" ]]; then
    "$VENV_LLM/bin/python" - <<'EOF'
try:
    import transformers, torch
    print(f"  transformers {transformers.__version__}"
          f"   (Gemma 4 needs >= 5.5.0, Qwen3.5 >= 5.0)")
    print(f"  cuda {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        g = torch.cuda.get_device_properties(0)
        print(f"  gpu  {g.name}  {g.total_memory / 1e9:.0f} GB")
except Exception as e:
    print(f"  MISS ({type(e).__name__})")
EOF
  else
    echo "  NOT BUILT — run ./run.sh setup-llm (the llm/cot/probe arms need it)"
  fi
  echo
  echo "files:"
  for f in run_hesitancy.py hesitancy_prompts.py models.py reanalyze.py \
           error_analysis.py requirements.txt; do
    [[ -f "$HERE/$f" ]] && echo "  ok   $f" || echo "  MISS $f"
  done
  ;;

setup)
  sudo apt install -y python3.12-venv
  # Downloading torch takes a while, so do it in tmux where an SSH drop
  # cannot kill it. FORCE_FG=1 ./run.sh setup to run in the foreground.
  if [[ "${FORCE_FG:-0}" == "1" ]] || ! command -v tmux >/dev/null; then
    install_all
  else
    in_tmux "setup" "bash '$HERE/run.sh' _install_fg"
    echo
    echo "setup is running in tmux. when it finishes: ./run.sh smoke <your.csv>"
  fi
  ;;

setup-llm)
  # Second venv, transformers 5.x, for the generative arm only.
  use_llm_env
  if [[ "${FORCE_FG:-0}" == "1" ]] || ! command -v tmux >/dev/null; then
    install_all
  else
    in_tmux "setup-llm" "bash '$HERE/run.sh' _install_fg_llm"
    echo
    echo "llm venv is building in tmux. when it finishes: ./run.sh probe <your.csv>"
  fi
  ;;

_install_fg) install_all ;;   # internal target used by the tmux setup window
_install_fg_llm) use_llm_env; install_all ;;

check)
  use_llm_env; ensure_env
  "$PY" "$HERE/run_hesitancy.py" /dev/null --check-models \
    --nli-models "${NLI_MODELS[@]}" --llm-models "$LLM_SWEEP" || true
  echo
  echo "GATED     -> accept the licence on the model page, then: $VENV/bin/hf auth login"
  echo "NOT FOUND -> repo renamed; find the current id and edit models.py"
  ;;

smoke)
  need_csv "${2:-}"; ensure_env
  csv="$(abspath "$2")"
  echo ">> smoke: 30 posts, 1 small model, foreground"
  "$PY" "$HERE/run_hesitancy.py" "$csv" \
    --outdir "$OUTROOT/smoke" --limit 30 --modes nli \
    --nli-models "MoritzLaurer/deberta-v3-base-zeroshot-v2.0" \
    --bootstrap 200 --no-ablation
  echo
  echo "ok. inspect $OUTROOT/smoke/predictions.csv, then: ./run.sh nli $2"
  ;;

nli)
  need_csv "${2:-}"; ensure_env
  csv="$(abspath "$2")"
  in_tmux "nli" "'$PY' '$HERE/run_hesitancy.py' '$csv' \
    --outdir '$OUTROOT/nli' --modes nli absa \
    --methods M1_naive M1_definition M2_facets \
    --nli-models ${NLI_MODELS[*]} --nli-batch-size 32 --bootstrap 2000"
  ;;

probe)
  need_csv "${2:-}"; use_llm_env; ensure_env
  csv="$(abspath "$2")"
  "$PY" "$HERE/run_hesitancy.py" "$csv" --probe-llm --limit 2 \
    --modes llm --llm-models "$LLM_SWEEP"
  ;;

llm)
  need_csv "${2:-}"; use_llm_env; ensure_env
  csv="$(abspath "$2")"
  in_tmux "llm" "'$PY' '$HERE/run_hesitancy.py' '$csv' \
    --outdir '$OUTROOT/llm' --modes llm \
    --methods M1_naive M1_definition M2_facets \
    --llm-models $LLM_SWEEP --llm-batch-size 8 --bootstrap 2000"
  ;;

exemplars)
  need_csv "${2:-}"; ensure_env
  "$PY" "$HERE/make_exemplars.py" "$(abspath "$2")" \
    --shots "${SHOTS:-4}" --out "$HERE/exemplars.csv"
  ;;

corrections)
  ensure_env
  if [[ "${2:-}" == "--apply" ]]; then
    "$PY" "$HERE/apply_corrections.py" "${3:?gold csv}" \
      "${4:-$HERE/corrections.csv}" --out "${5:-$HERE/gold_merged_v2.csv}"
  else
    "$PY" "$HERE/apply_corrections.py" \
      --template "${2:-$HERE/exemplars.csv}" --out "$HERE/corrections.csv"
  fi
  ;;

checkex)
  # GOLD=<csv> also resolves every source_row against the gold file, which is
  # what catches an exemplar that would be silently dropped at run time.
  ensure_env
  "$PY" "$HERE/make_exemplars.py" --validate "${2:-$HERE/exemplars.csv}" \
    ${GOLD:+--gold "$GOLD"}
  ;;

explainex)
  # ./run.sh explainex gold.csv [exemplars.csv] — dump sheet vs gold per row
  ensure_env
  "$PY" "$HERE/make_exemplars.py" --explain "${3:-$HERE/exemplars.csv}" \
    --gold "${2:?gold csv}"
  ;;

repairex)
  # ./run.sh repairex gold.csv [exemplars.csv] -> exemplars_fixed.csv
  ensure_env
  "$PY" "$HERE/make_exemplars.py" --repair "${3:-$HERE/exemplars.csv}" \
    --gold "${2:?gold csv}" --out "$HERE/exemplars_fixed.csv"
  ;;

candidates)
  # ./run.sh candidates complacency gold.csv  -> valid source_rows to pick from
  ensure_env
  "$PY" "$HERE/make_exemplars.py" --candidates "${2:?axis}" --gold "${3:?gold csv}"
  ;;

cot)
  # Few-shot + reasoning. Only the 1-condition arms: M2 would need 4-7
  # generations per post per axis, which is not worth the wall clock.
  need_csv "${2:-}"; use_llm_env; ensure_env
  csv="$(abspath "$2")"
  if [[ -n "${EXEMPLARS:-}" ]]; then
    [[ -f "$HERE/exemplars.csv" ]] || die "EXEMPLARS=1 but $HERE/exemplars.csv is missing — run ./run.sh exemplars <csv> first"
    shotarg="--exemplars '$HERE/exemplars.csv'"
  else
    shotarg="--shots ${SHOTS:-4}"
  fi
  in_tmux "cot" "'$PY' '$HERE/run_hesitancy.py' '$csv' \
    --outdir '$OUTROOT/cot' \
    --modes llm --cot $shotarg \
    --axes ${AXES:-confidence complacency convenience} \
    --methods ${METHODS:-M1_naive M1_definition M3_rubric} \
    --llm-models $LLM_SWEEP --llm-batch-size 4 \
    --cot-max-new-tokens ${COT_TOKENS:-160} --bootstrap 2000"
  ;;

all)
  need_csv "${2:-}"; ensure_env
  csv="$(abspath "$2")"
  in_tmux "all" "'$PY' '$HERE/run_hesitancy.py' '$csv' \
      --outdir '$OUTROOT/nli' --modes nli absa \
      --nli-models ${NLI_MODELS[*]} --nli-batch-size 32 --bootstrap 2000 \
    && '$PY' '$HERE/run_hesitancy.py' '$csv' \
      --outdir '$OUTROOT/llm' --modes llm \
      --llm-models $LLM_SWEEP --llm-batch-size 8 --bootstrap 2000"
  ;;

analyze)
  ensure_env
  "$PY" "$HERE/reanalyze.py" "${2:-$OUTROOT/nli}" "${@:3}"
  ;;

errors)
  ensure_env
  "$PY" "$HERE/error_analysis.py" "${2:-$OUTROOT/nli}" "${@:3}"
  ;;

ensemble)
  ensure_env
  "$PY" "$HERE/ensemble.py" "${2:-$OUTROOT/nli}" "${@:3}"
  ;;

power)
  ensure_env
  "$PY" "$HERE/power.py" "${@:2}"
  ;;

aggregate)
  ensure_env
  "$PY" "$HERE/aggregate.py" "${2:-$OUTROOT/llm}" "${@:3}"
  ;;

attach)
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux attach -t "$SESSION"
  else
    echo "no tmux session '$SESSION'."
    echo "Either the job finished and you closed the pane, or it never started."
    last="$(ls -t "$LOGDIR"/*.log 2>/dev/null | head -1 || true)"
    if [[ -n "$last" ]]; then
      echo
      echo "most recent log: $last"
      echo "--- tail ---"; tail -n 25 "$last"
      grep -q "finished OK" "$last" 2>/dev/null \
        && echo "--- that job SUCCEEDED; nothing is wrong ---" \
        || echo "--- no success marker: the job did not complete ---"
    else
      echo "no logs in $LOGDIR at all — the job never produced output."
      echo "run it in the foreground to see the error:  FORCE_FG=1 ./run.sh setup"
    fi
  fi
  ;;

logs)
  last="$(ls -t "$LOGDIR"/*.log 2>/dev/null | head -1 || true)"
  [[ -n "$last" ]] || die "no logs in $LOGDIR"
  echo "== $last =="; tail -n "${2:-60}" "$last"
  ;;

status)
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' alive:"; tmux list-windows -t "$SESSION"
  else
    echo "no tmux session '$SESSION' (finished, or never started)"
  fi
  [[ -f "$STAMP_OK" ]] \
    && echo "setup: complete ($(cat "$STAMP_OK"))" \
    || echo "setup: NOT complete — ./run.sh setup"
  echo; echo "recent logs:"; ls -lt "$LOGDIR"/*.log 2>/dev/null | head -6 || \
    echo "  (none)"
  ;;

kill) tmux kill-session -t "$SESSION" 2>/dev/null && echo killed || echo "nothing to kill" ;;

*) sed -n '2,22p' "$0" ;;
esac
