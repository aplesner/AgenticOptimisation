#!/usr/bin/env bash
# Run several configs through the agent phase (run_agent.sh) in parallel,
# locally. Does NOT verify/benchmark — ship the resulting run bundles with
# upload.sh and verify them on the cluster (or run run_verify.sh locally).
#
# Usage:
#   ./benchmark/harness/run_local.sh benchmark/configs/sonnet-5.sh benchmark/configs/sonnet-4-6.sh
#   PARALLEL=2 ./benchmark/harness/run_local.sh benchmark/configs/*.sh
#
# Each argument is a config file (a shell script that `export`s knobs, see
# benchmark/configs/). The run name for each config is derived from its
# filename (config's basename without .sh). Concurrency is capped by
# PARALLEL (default 3).
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: run_local.sh <config.sh> [config.sh ...]" >&2; exit 1; }

PARALLEL=${PARALLEL:-3}
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

configs=("$@")
run_names=()

# Concurrency gate: block until fewer than PARALLEL background jobs remain.
# Poll `jobs -rp` with a short sleep rather than `wait -n` (bash >= 4.3 only;
# macOS ships bash 3.2). Per-run results are read back from status files, not
# from job exit codes, so we never wait on a specific pid.
wait_for_slot() {
    while [[ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]]; do
        sleep 0.5
    done
}

i=0
for cfg in "${configs[@]}"; do
    [[ -f "$cfg" ]] || { echo "error: config file '$cfg' not found" >&2; exit 1; }
    base="$(basename "$cfg")"
    # run_agent.sh's precedence is "positional arg > CONFIG file", so we
    # always pass a run name derived from the config's filename here (a
    # config that wants a different name should be invoked directly, e.g.
    # `./benchmark/configs/sonnet-5.sh my-name`, rather than through this
    # parallel runner).
    run_name="${base%.sh}"
    run_names+=("$run_name")

    wait_for_slot
    echo "== launching $run_name (config: $cfg) =="
    (
        if CONFIG="$cfg" bash "$BENCH/harness/run_agent.sh" "$run_name" \
                > "$TMP_DIR/$i.log" 2>&1; then
            echo 0 > "$TMP_DIR/$i.status"
        else
            echo 1 > "$TMP_DIR/$i.status"
        fi
    ) &
    i=$((i + 1))
done

echo "== waiting for ${#run_names[@]} agent run(s), PARALLEL=$PARALLEL =="
wait

failed=()
ok=()
for idx in "${!run_names[@]}"; do
    name="${run_names[$idx]}"
    echo "---- log for $name ----"
    cat "$TMP_DIR/$idx.log" || true
    status="$(cat "$TMP_DIR/$idx.status" 2>/dev/null || echo 1)"
    if [[ "$status" == "0" ]]; then
        ok+=("$name")
    else
        failed+=("$name")
    fi
done

echo ""
echo "== summary =="
for name in "${ok[@]:-}"; do
    [[ -n "$name" ]] || continue
    sol="$BENCH/runs/$name/workspace/solution.py"
    if [[ -f "$sol" ]]; then
        echo "  OK    $name  (solution.py produced)"
    else
        echo "  WARN  $name  (agent exited 0 but no solution.py)"
    fi
done
for name in "${failed[@]:-}"; do
    [[ -n "$name" ]] || continue
    echo "  FAIL  $name  (see $BENCH/runs/$name/agent.log)"
done

if [[ ${#ok[@]} -gt 0 ]]; then
    echo ""
    echo "next: ./benchmark/harness/upload.sh ${ok[*]}"
fi
