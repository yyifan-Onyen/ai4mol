#!/usr/bin/env bash
# Start the local LigOpt workspace using this checkout and the project interpreter.
set -euo pipefail
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
python_bin="${LIGOPT_PYTHON:-python3}"
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -m ligand_opt studio "$@"
