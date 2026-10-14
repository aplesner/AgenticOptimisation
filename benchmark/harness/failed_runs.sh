#!/usr/bin/env bash
# List agent runs whose agent phase did not exit cleanly, so they can be
# re-run. A run lands here when it exhausted sweep.sh's retries -- almost
# always a transient provider error, not a model failure.
#
# Its last attempt is still on disk and WILL be submitted and scored if left
# alone, which under-represents the model (the session was cut short). Delete
# and re-run instead, once whatever was failing has cleared:
#
#   ./benchmark/harness/failed_runs.sh gpt-5-6-luna-openai-v2
#   ./benchmark/harness/failed_runs.sh gpt-5-6-luna-openai-v2 --delete
#   CONCURRENCY=2 ./benchmark/harness/sweep.sh \
#       benchmark/configs/gpt-5-6-luna-openai-v2.sh gpt-5-6-luna-openai-v2 <tasks>
#
# sweep.sh skips run directories that already exist, so a re-run only picks up
# what --delete removed.
set -uo pipefail

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix=${1:-}
delete=0
[[ "${2:-}" == "--delete" ]] && delete=1

found=0
for meta in "$BENCH"/runs/*/run_meta.json; do
    dir=$(dirname "$meta")
    run=$(basename "$dir")
    case "$run" in *.attempt*) continue ;; esac
    [[ -n "$prefix" && "$run" != "$prefix"__* ]] && continue
    status=$(python3 -c "import json;print(json.load(open('$meta')).get('agent_exit_status',0))" 2>/dev/null || echo "?")
    [[ "$status" == "0" ]] && continue
    stop=$(python3 -c "import json;print(json.load(open('$dir/workspace/agent_stats.json')).get('stop_reason','?'))" 2>/dev/null || echo "?")
    sol="no solution"
    [[ -f "$dir/workspace/solution.py" ]] && sol="has solution.py"
    attempts=$(ls -d "$BENCH/runs/$run".attempt* 2>/dev/null | wc -l | tr -d ' ')
    printf '%-52s exit=%s  %-14s %-15s attempts=%s\n' "$run" "$status" "$stop" "$sol" "$((attempts + 1))"
    found=$((found + 1))
    if [[ $delete == 1 ]]; then
        rm -rf "$dir" "$BENCH/runs/$run".attempt*
        echo "    deleted (will be re-run by the next sweep)"
    fi
done

if [[ $found -eq 0 ]]; then
    echo "no failed runs${prefix:+ under $prefix}"
else
    echo
    echo "$found failed run(s)."
    [[ $delete == 0 ]] && echo "re-run them: pass --delete, then re-run sweep.sh with those task slugs."
fi
