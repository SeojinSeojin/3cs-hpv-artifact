#!/usr/bin/env bash
# ./setup.sh   -> .venv-llm with the exact versions in requirements-llm.lock.txt
#
# Handles the two problems hit before:
#   - triton compiles a C stub on first GPU use and needs Python.h; if the
#     system Python has no headers (and no sudo), a uv-managed Python is used
#   - gpt-oss MXFP4 needs a kernels version matched to transformers; the lock
#     pins a pair that works (transformers 5.22.1 + kernels 0.17.2)
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-.venv-llm}"
LOCK=requirements-llm.lock.txt

has_headers() {
  "$1" -c 'import os, sys, sysconfig; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")) else 1)'
}

make_managed_venv() {
  # uv otherwise reuses a system python3.12 if it finds one, headers or not
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  export UV_PYTHON_PREFERENCE=only-managed
  uv python install 3.12
  uv venv "$VENV" --python 3.12 --seed
}

# an existing venv without Python.h is rebuilt (packages come back from the lock)
if [[ -x "$VENV/bin/python" ]] && ! has_headers "$VENV/bin/python"; then
  echo ">> $VENV has no Python.h (triton/gpt-oss needs it); rebuilding it"
  rm -rf "$VENV"
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  if has_headers python3; then
    echo ">> creating $VENV with system python3"
    python3 -m venv "$VENV"
  else
    echo ">> system python3 has no Python.h; using a uv-managed Python 3.12"
    make_managed_venv
  fi
fi
if ! has_headers "$VENV/bin/python"; then
  echo "!! $VENV still has no Python.h. Rebuilding with a uv-managed Python."
  rm -rf "$VENV"; make_managed_venv
  has_headers "$VENV/bin/python" || { echo "!! could not get a Python with headers; see README"; exit 1; }
fi
echo ">> $VENV python: $("$VENV/bin/python" -c 'import sys; print(sys.executable, sys.version.split()[0])') (headers ok)"

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/pip" install -r "$LOCK"

echo; echo ">> checking imports"
"$VENV/bin/python" - <<'PY'
import importlib, sys
need = ["torch", "transformers", "kernels", "accelerate", "tokenizers", "huggingface_hub",
        "numpy", "pandas", "sklearn", "scipy", "openpyxl", "ftfy", "statsmodels",
        "matplotlib", "tabulate", "sentencepiece"]
bad = []
for m in need:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m:<16} {getattr(mod, '__version__', '')}")
    except Exception as e:
        bad.append(m); print(f"  FAIL {m}: {e}")
import torch
print(f"\n  cuda {torch.cuda.is_available()}")
if torch.cuda.is_available():
    g = torch.cuda.get_device_properties(0); print(f"  gpu  {g.name}  {g.total_memory / 1e9:.0f} GB")
sys.exit(1 if bad else 0)
PY
echo; echo "done. use it with:  source env.sh && $VENV/bin/python ..."
echo "or put $VENV/bin first on PATH:  export PATH=\"$PWD/$VENV/bin:\$PATH\""