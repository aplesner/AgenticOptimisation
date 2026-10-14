#!/usr/bin/env bash
# Launch the v2 pack: 35 wide-scipy tasks x 3 models, unbudgeted.
#
# The three models run IN PARALLEL, one sweep each, CONCURRENCY tasks at a time
# within each. An earlier version ran them sequentially; that was wrong for a
# reason the first launch demonstrated within ten minutes — an OpenAI streaming
# incident took out every luna run, and because luna was first, the whole pack
# was stalled behind a provider that only one of the three models uses. Running
# them in parallel confines a provider problem to its own model.
#
# CONCURRENCY (default 3) is per model, so the default is 9 concurrent agents.
# That is comfortable on a 14-core machine: an agent phase is almost entirely
# network-wait (measured at 0.3-1.4% CPU per agent), and each agent's tool
# processes are capped at $CPUS threads by run_agent.sh. The binding constraint
# is not the machine but that agents run their own timing benchmarks and
# contend during those bursts, which can push a model toward a worse
# optimization. That never touches the score — scoring is on arton10,
# sequential and exclusive — but it does change what gets submitted, so
# CONCURRENCY MUST BE THE SAME FOR EVERY MODEL IN A PACK. Changing it partway
# makes it an uncontrolled variable between models; re-run anything measured
# under a different value.
#
# Usage:
#   nohup ./benchmark/harness/launch_v2.sh > /tmp/v2-launch.log 2>&1 &
#
# Per-model logs land in /tmp/v2-<model>.log; per-run logs in
# benchmark/runs/_sweep-logs/.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH="$(cd "$HERE/.." && pwd)"

export CONCURRENCY=${CONCURRENCY:-3}

# The 35 wide-scipy tasks: every task except the six rvs-family ones, which
# target scipy/stats/_multivariate.py and are scored as their own suite.
tasks=$(ls "$BENCH/task" | grep -vxE "rvs|logpdf|pdf|entropy|fit|multinomial-cov")
n=$(echo "$tasks" | wc -l | tr -d ' ')
[[ $n -eq 35 ]] || { echo "error: expected 35 wide tasks, found $n" >&2; exit 2; }

echo "== v2 pack: 3 models x $n tasks, concurrency $CONCURRENCY each =="
echo "== started $(date -u +%Y-%m-%dT%H:%M:%SZ) =="

pids=""
launch() {
    local config=$1 prefix=$2 log=$3
    echo "-- $prefix -> $log"
    # shellcheck disable=SC2086
    "$HERE/sweep.sh" "$BENCH/configs/$config" "$prefix" $tasks > "$log" 2>&1 &
    pids="$pids $!"
}

launch gpt-5-6-luna-openrouter-v2.sh   gpt-5-6-luna-openrouter-v2   /tmp/v2-luna.log
launch kimi-k3-pi-v2.sh                kimi-k3-pi-v2                /tmp/v2-kimi.log
launch deepseek-v4-flash-0731-pi-v2.sh deepseek-v4-flash-0731-pi-v2 /tmp/v2-deepseek.log

# shellcheck disable=SC2086
wait $pids

echo
echo "== v2 pack complete: $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
echo "next:"
echo "  1. ./benchmark/harness/failed_runs.sh <prefix>            # what failed on the provider, not on merit"
echo "  2. ./benchmark/harness/failed_runs.sh <prefix> --delete   # then re-run sweep.sh for those tasks"
echo "  3. ./benchmark/cluster/submit.sh --all                    # verify on arton10"
