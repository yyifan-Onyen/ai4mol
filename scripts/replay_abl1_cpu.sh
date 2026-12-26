#!/usr/bin/env bash
# Reproduce both paper replays and the ABL1 session/greedy comparison.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
run_root=${1:?Supply a new output directory}
mkdir -p "$(dirname "$run_root")"
mkdir "$run_root"
run_root=$(cd "$run_root" && pwd)
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
task=data/demo/codex_smoke.yaml
cp "$task" "$run_root/input.yaml"
run() {
    printf '%q ' "$@" >> "$run_root/commands.sh"
    printf '\n' >> "$run_root/commands.sh"
    "$@"
}
printf '#!/usr/bin/env bash\ncd %q\nexport PATH=%q CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1\n' "$project" "$PATH" > "$run_root/commands.sh"
run ligopt replay-bindclaw "$task" --seed 2026 --search-dockings 3 --output "$run_root/bindclaw"
run ligopt replay-claude "$task" --seed 2026 --search-dockings 3 --output "$run_root/claude"
run ligopt run "$task" --method geometry --seed 2026 --output "$run_root/geometry"
printf 'ligopt run %q --method interactive --seed 2026 --output %q < examples/abl1_cpu_actions.jsonl\n' "$task" "$run_root/interactive" >> "$run_root/commands.sh"
ligopt run "$task" --method interactive --seed 2026 --output "$run_root/interactive" < examples/abl1_cpu_actions.jsonl
run ligopt run "$task" --method greedy --seed 2026 --output "$run_root/greedy"
