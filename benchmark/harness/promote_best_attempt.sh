#!/usr/bin/env bash
# For runs whose agent phase failed every attempt, keep the BEST attempt rather
# than the last one.
#
# Why this exists. sweep.sh archives each failed attempt as <run>.attempt<N> and
# leaves the final attempt in place as the run. That is wrong when the failures
# are transient: a deepseek run died on "Network connection lost" after 42
# minutes and 46.5k output tokens with a finished solution.py on disk, and if
# its retries had each died after two minutes, the two-minute attempt would have
# been the one scored. Last is not best.
#
# "Best" = furthest through the work, measured by output tokens (a direct proxy
# for how much of the session actually happened), among attempts that produced a
# solution.py at all. Ties break toward longer wall time.
#
# Only touches runs whose surviving attempt has a non-zero agent_exit_status, so
# a cleanly completed run is never reshuffled.
#
# Usage:
#   ./benchmark/harness/promote_best_attempt.sh [run-prefix]          # report
#   ./benchmark/harness/promote_best_attempt.sh [run-prefix] --apply  # promote
set -uo pipefail

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prefix=${1:-}
apply=0
[[ "${2:-}" == "--apply" ]] && apply=1

score_of() {  # echoes "<output_tokens> <wall_seconds>", or nothing
    python3 - "$1" <<'PY' 2>/dev/null
import json, os, sys
d = sys.argv[1]
if not os.path.exists(os.path.join(d, "workspace", "solution.py")):
    sys.exit(1)
try:
    s = json.load(open(os.path.join(d, "workspace", "agent_stats.json")))
except Exception:
    sys.exit(1)
print(s.get("output_tokens") or 0, s.get("wall_seconds") or 0)
PY
}

changed=0
for meta in "$BENCH"/runs/*/run_meta.json; do
    dir=$(dirname "$meta"); run=$(basename "$dir")
    case "$run" in *.attempt*) continue ;; esac
    [[ -n "$prefix" && "$run" != "$prefix"__* ]] && continue
    status=$(python3 -c "import json;print(json.load(open('$meta')).get('agent_exit_status',0))" 2>/dev/null || echo 0)
    [[ "$status" == "0" ]] && continue
    ls -d "$BENCH/runs/$run".attempt* >/dev/null 2>&1 || continue

    best_dir="$dir"; best_tok=-1; best_wall=-1
    read -r t w <<<"$(score_of "$dir")" || true
    [[ -n "${t:-}" ]] && { best_tok=$t; best_wall=$w; }

    for a in "$BENCH/runs/$run".attempt*; do
        read -r at aw <<<"$(score_of "$a")" || continue
        [[ -z "${at:-}" ]] && continue
        if (( at > best_tok )) || { (( at == best_tok )) && (( ${aw%.*} > ${best_wall%.*} )); }; then
            best_dir="$a"; best_tok=$at; best_wall=$aw
        fi
    done

    if [[ "$best_dir" == "$dir" ]]; then
        echo "  $run: final attempt is already the best (${best_tok} tok)"
        continue
    fi
    echo "  $run: promote $(basename "$best_dir") (${best_tok} tok) over the final attempt"
    changed=$((changed + 1))
    if [[ $apply == 1 ]]; then
        mv "$dir" "$dir.superseded"
        mv "$best_dir" "$dir"
        echo "      promoted; previous final kept as $(basename "$dir").superseded"
    fi
done

echo
if [[ $changed -eq 0 ]]; then
    echo "nothing to promote${prefix:+ under $prefix}"
elif [[ $apply == 0 ]]; then
    echo "$changed run(s) would be changed — re-run with --apply"
else
    echo "$changed run(s) promoted"
fi
