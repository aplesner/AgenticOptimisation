#!/usr/bin/env bash
# Run one config over many tasks, N agent phases at a time.
#
# Usage:
#   ./benchmark/harness/sweep.sh <config.sh> <run-prefix> <task> [<task> ...]
#   CONCURRENCY=2 ./benchmark/harness/sweep.sh configs/kimi-k3-pi-v2.sh kimi-v2 lfilter detrend
#
# Each task becomes run "<run-prefix>__<task>". Already-existing run
# directories are skipped, so re-running the sweep resumes rather than
# restarting -- and never clobbers a completed run (run_agent.sh refuses an
# existing workspace anyway, but skipping keeps the log readable).
#
# CONCURRENCY defaults to 2. Raising it competes for the same laptop the agent
# is running its own timing loops on. That does not corrupt the score -- timing
# happens later on a dedicated cluster node -- but it does distort what the
# agent measures while it works, and thus which optimizations it believes in.
#
# Written for bash 3.2 (macOS default): no associative arrays, no `wait -n`.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$(cd "$HERE/.." && pwd)"

config=${1:?usage: sweep.sh <config.sh> <run-prefix> <task>...}
prefix=${2:?usage: sweep.sh <config.sh> <run-prefix> <task>...}
shift 2
[[ $# -gt 0 ]] || { echo "usage: sweep.sh <config.sh> <run-prefix> <task>..." >&2; exit 2; }

[[ -f "$config" ]] || { echo "error: no config at $config" >&2; exit 2; }
config="$(cd "$(dirname "$config")" && pwd)/$(basename "$config")"

CONCURRENCY=${CONCURRENCY:-2}
LOGDIR=${LOGDIR:-$BENCH/runs/_sweep-logs}
mkdir -p "$LOGDIR"

started=0
skipped=0
pids=""

wait_for_slot() {
    # bash 3.2 has no `wait -n`; poll the recorded pids instead.
    while :; do
        local live=""
        local n=0
        for pid in $pids; do
            if kill -0 "$pid" 2>/dev/null; then
                live="$live $pid"
                n=$((n + 1))
            fi
        done
        pids="$live"
        [[ $n -lt $CONCURRENCY ]] && return 0
        sleep 5
    done
}

MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}

attempt_run() {
    # Run one task, retrying a failed AGENT PHASE.
    #
    # This exists because the agent phase fails for reasons that have nothing
    # to do with the model: a smoke test on this pack died on an upstream
    # "OpenAI API error (520): 520 status code (no body)" after 109 s, having
    # already written a solution.py. Over ~100 long unbudgeted runs, transient
    # provider errors are a certainty, and scoring one as "the model did not
    # solve this task" would be false.
    #
    # A failed attempt is preserved as <run>.attempt<N> rather than deleted --
    # same convention as the hand-retried v1 runs -- so the failure stays
    # auditable and can be told apart from a model that genuinely gave up.
    local run=$1 task=$2 log=$3
    local attempt=1
    while :; do
        CONFIG="$config" TASK="$task" "$HERE/run_agent.sh" "$run" \
            >> "$log" 2>&1 < /dev/null
        local status=$?
        [[ $status -eq 0 ]] && return 0
        if [[ $attempt -ge $MAX_ATTEMPTS ]]; then
            echo "-- $run FAILED after $attempt attempt(s) (last status $status)" >&2
            echo "[sweep] giving up after $attempt attempts (status $status)" >> "$log"
            return "$status"
        fi
        echo "-- $run: agent phase exited $status, retrying ($attempt/$MAX_ATTEMPTS)" >&2
        echo "[sweep] attempt $attempt exited $status; retrying" >> "$log"
        mv "$BENCH/runs/$run" "$BENCH/runs/$run.attempt$attempt" 2>/dev/null
        attempt=$((attempt + 1))
        sleep 30   # let a transient upstream failure clear
    done
}

echo "== sweep: config=$(basename "$config") prefix=$prefix tasks=$# concurrency=$CONCURRENCY =="
for task in "$@"; do
    run="${prefix}__${task}"
    if [[ -e "$BENCH/runs/$run" ]]; then
        echo "-- skip $run (already exists)"
        skipped=$((skipped + 1))
        continue
    fi
    wait_for_slot
    log="$LOGDIR/$run.log"
    echo "-- start $run  (log: $log)"
    # stdin from /dev/null: the agent CLI is a session leader with no
    # controlling terminal and must never block waiting to be typed at.
    attempt_run "$run" "$task" "$log" &
    pids="$pids $!"
    started=$((started + 1))
    sleep 2   # stagger startup so N agents don't hit the provider at once
done

echo "== all $started run(s) launched; waiting for stragglers =="
wait
echo "== sweep done: $started started, $skipped skipped =="
echo "   logs: $LOGDIR"
