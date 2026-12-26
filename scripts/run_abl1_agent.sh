#!/usr/bin/env bash
# Run one autonomous OpenAI task, then review the locked submission separately.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -ne 1 || -z "${1:-}" || ( "$1" == -* && "$1" != --preflight && "$1" != --offline-preflight ) ]]; then
    echo "Usage: bash scripts/run_abl1_agent.sh --offline-preflight | --preflight | <new-output-directory>" >&2
    exit 2
fi
if [[ "$1" != --* ]]; then
    output=$(realpath -m -- "$1")
fi
cd "$project"
export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
task=data/demo/codex_smoke.yaml
data_root="${LIGOPT_DATA_ROOT:-$HOME/.local/share/ai4mol}"
assays="$data_root/datasets/chembl/prepared/abl1_mouse_P00520_IC50/split.csv"
options=(--profile agent --evidence-mode required --assays "$assays")
if [[ "$1" == --offline-preflight ]]; then
    exec ligopt validate-task "$task" "${options[@]}"
fi
if [[ "$1" == --preflight ]]; then
    exec ligopt validate-task "$task" "${options[@]}" --check-codex
fi
ligopt run "$task" --method codex "${options[@]}" --seed 2026 --review --output "$output"
# Rendering is local. If interrupted, rerun only export-bundle on the committed run.
export PYTHONPATH="$data_root/tools/glue-review:${PYTHONPATH:-}"
if ! ligopt export-bundle "$output" --assays "$assays" --output "$output/report" >&2; then
    echo "Search and review saved. Retry only the local report export." >&2
    printf 'ligopt export-bundle %q --assays %q --output %q\n' "$output" "$assays" "$output/report" >&2
    exit 1
fi
