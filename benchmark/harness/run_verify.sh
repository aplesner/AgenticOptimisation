#!/usr/bin/env bash
# Verify + leaderboard phase (runs on the cluster, or locally for a single-
# machine run):
#   3. run the verifier on the produced solution.py (fresh container, no network)
#   4. regenerate the leaderboard
#
# Only needs the run bundle at benchmark/runs/<run-name>/ to have been
# produced by run_agent.sh (locally or shipped via upload.sh) — i.e.
# workspace/solution.py and workspace/agent_stats.json must exist.
#
# Usage:
#   ./benchmark/harness/run_verify.sh <run-name>
#   ENGINE=docker ./benchmark/harness/run_verify.sh my-run
set -euo pipefail

RUN_NAME=${1:-}
[[ -n "$RUN_NAME" ]] || { echo "usage: run_verify.sh <run-name>" >&2; exit 1; }

ENGINE=${ENGINE:-podman}
IMG=${IMG:-agentic-opt-bench}
MEMORY=${MEMORY:-8g}
CPUS=${CPUS:-4}

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BENCH/.." && pwd)"
RUN_DIR="$BENCH/runs/$RUN_NAME"
WS="$RUN_DIR/workspace"

[[ -d "$WS" ]] || { echo "error: $WS not found — run run_agent.sh (or upload.sh from another machine) first" >&2; exit 1; }
[[ -f "$WS/solution.py" ]] || { echo "error: $WS/solution.py not found — agent phase did not produce a solution" >&2; exit 1; }
[[ -f "$WS/agent_stats.json" ]] || { echo "error: $WS/agent_stats.json not found — agent phase did not produce stats" >&2; exit 1; }

# Which task was this run for? Precedence: TASK env > run_meta.json > default rvs.
if [[ -z "${TASK:-}" && -f "$RUN_DIR/run_meta.json" ]]; then
    TASK=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("task") or "rvs")' "$RUN_DIR/run_meta.json" 2>/dev/null || echo rvs)
fi
TASK=${TASK:-rvs}
case "$TASK" in
    rvs)     VERIFIER="verify.py" ;;
    logpdf)  VERIFIER="verify_logpdf.py" ;;
    pdf)     VERIFIER="verify_pdf.py" ;;
    entropy) VERIFIER="verify_entropy.py" ;;
    fit)     VERIFIER="verify_fit.py" ;;
    *) echo "error: unknown TASK '$TASK' (expected: rvs logpdf pdf entropy fit)" >&2; exit 1 ;;
esac

echo "config: run=$RUN_NAME task=$TASK verifier=$VERIFIER mem=$MEMORY cpus=$CPUS engine=$ENGINE"

if ! "$ENGINE" image inspect "$IMG" >/dev/null 2>&1; then
    echo "== [0/2] building image (not found locally) =="
    "$ENGINE" build -q -t "$IMG" -f "$BENCH/Dockerfile" "$REPO"
fi

echo "== [1/2] verifier phase (offline container) =="
"$ENGINE" run --rm \
    --network=none \
    --memory="$MEMORY" --memory-swap="$MEMORY" --cpus="$CPUS" \
    -v "$WS":/workspace:ro \
    -v "$RUN_DIR":/out \
    "$IMG" \
    timeout 3600 python3 "/bench/verifier/$VERIFIER" \
        --solution /workspace/solution.py \
        --original /bench/original/multivariate.py \
        --agent-stats /workspace/agent_stats.json \
        --run-name "$RUN_NAME" \
        --out /out/result.json \
    | tee "$RUN_DIR/verify.log" \
    || echo "(verifier reported failure — see $RUN_DIR/verify.log)"

cp "$RUN_DIR/result.json" "$BENCH/results/$RUN_NAME.json"

echo "== [2/2] leaderboard =="
python3 "$BENCH/leaderboard.py" "$BENCH/results" "$BENCH/LEADERBOARD.html"
echo "open $BENCH/LEADERBOARD.html"
