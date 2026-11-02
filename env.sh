# source env.sh  -> every script can import the shared modules in code/common
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$ROOT/code/common${PYTHONPATH:+:$PYTHONPATH}"
