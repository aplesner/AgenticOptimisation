#!/usr/bin/env bash
# Synchronize verifier source and selected agent submissions to net_scratch.
# Usage:
#   ./benchmark/cluster/sync.sh                  # source only
#   ./benchmark/cluster/sync.sh run-a run-b      # source + selected runs
#   ./benchmark/cluster/sync.sh --all            # source + every agent solution
# Baselines can be named explicitly: example-householder, example-scipy-wrapper,
# example-torch-hh, example-torch-hh-inplace, and example-wrong-gaussian.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"

runs=()
if [[ "${1:-}" == "--all" ]]; then
    while IFS= read -r path; do
        runs+=("$(basename "$(dirname "$(dirname "$path")")")")
    done < <(find "$REPO/benchmark/runs" -mindepth 3 -maxdepth 3 \
        -path '*/workspace/solution.py' -type f | sort)
    shift
else
    runs=("$@")
fi

ssh "$CLUSTER_SSH" "mkdir -p '$REMOTE_REPO' '$REMOTE_RUNS' '$REMOTE_RESULTS' '$REMOTE_LOGS' '$REMOTE_MANIFESTS' '$(dirname "$REMOTE_IMAGE")'"

echo "== source -> $CLUSTER_SSH:$REMOTE_REPO =="
rsync -az --delete \
    --exclude '.git/' \
    --exclude '.claude/' \
    --exclude '.pi/' \
    --exclude 'node_modules/' \
    --exclude 'benchmark/runs/' \
    --exclude 'benchmark/results/' \
    --exclude 'benchmark/LEADERBOARD.html' \
    "$REPO/" "$CLUSTER_SSH:$REMOTE_REPO/"

if [[ ${#runs[@]} -gt 0 ]]; then
    for run in "${runs[@]}"; do
        src="$REPO/benchmark/runs/$run"
        example=""
        case "$run" in
            example-householder)      example="$REPO/benchmark/examples/sol_householder.py" ;;
            example-scipy-wrapper)    example="$REPO/benchmark/examples/sol_scipy_wrapper.py" ;;
            example-torch-hh)         example="$REPO/benchmark/examples/sol_torch_hh.py" ;;
            example-torch-hh-inplace) example="$REPO/benchmark/examples/sol_torch_hh_inplace.py" ;;
            example-wrong-gaussian)   example="$REPO/benchmark/examples/sol_wrong_gaussian.py" ;;
        esac
        echo "== submission $run -> $CLUSTER_SSH:$REMOTE_RUNS/$run =="
        ssh "$CLUSTER_SSH" "mkdir -p '$REMOTE_RUNS/$run/workspace'"
        if [[ -n "$example" ]]; then
            [[ -f "$example" ]] || { echo "error: no baseline at $example" >&2; exit 1; }
            rsync -az "$example" "$CLUSTER_SSH:$REMOTE_RUNS/$run/workspace/solution.py"
        else
            [[ -f "$src/workspace/solution.py" ]] || {
                echo "error: no solution at $src/workspace/solution.py" >&2
                exit 1
            }
            files=(workspace/solution.py)
            [[ -f "$src/workspace/agent_stats.json" ]] && files+=(workspace/agent_stats.json)
            [[ -f "$src/run_meta.json" ]] && files+=(run_meta.json)
            (cd "$src" && rsync -azR "${files[@]}" "$CLUSTER_SSH:$REMOTE_RUNS/$run/")
        fi
    done
fi

echo "sync complete (${#runs[@]} submission(s))"
