#!/usr/bin/env bash
# Harness smoke test: run the real agent phase on a real task, then assert the
# run bundle is well-formed. Run this after touching run_agent.sh or
# agent_runner.py, before launching a pack.
#
# What it guards, and why each check exists:
#
#   run_meta.json exists and names the requested task
#       The stray reaper once aborted run_agent.sh before this file was
#       written (`lsof` exits 1 when it finds nothing, and `set -euo pipefail`
#       turned that into a fatal error). 70 runs lost their metadata, and
#       submit.sh silently defaulted them to task=rvs -- so 33 of them were
#       scored against the wrong verifier and failed with what looked like a
#       broken solution. Nothing else in the pipeline notices.
#
#   agent_stats.json exists and parses
#       Without it a run has no stop reason, no token count, and no way to
#       tell "the model was slow" from "a tool call hung".
#
#   the requested TASK actually reaches the agent
#       A config with a bare `export TASK="rvs"` silently overrides the
#       environment, because run_agent.sh sources CONFIG after it. That turns
#       a 35-task sweep into 35 runs of rvs under different names.
#
# Usage:
#   ./benchmark/harness/smoke_test.sh [task] [config]
# Defaults to the cheapest useful combination.
set -euo pipefail

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BENCH/.." && pwd)"

task=${1:-lfilter}
config=${2:-$BENCH/configs/gpt-5-6-luna-openai.sh}
run="smoke-$(date -u +%Y%m%dT%H%M%SZ)"
dir="$BENCH/runs/$run"

echo "== smoke test: task=$task config=$(basename "$config") run=$run =="

# A short clock on purpose: this checks the harness's bookkeeping, not the
# model's optimization. Whatever the agent managed to write is irrelevant here.
#
# A non-zero agent status is NOT a smoke-test failure: a transient upstream
# error is exactly the case where the bundle most needs to survive, so keep
# going and let the assertions decide.
set +e
CONFIG="$config" TASK="$task" MAX_SECONDS=${SMOKE_MAX_SECONDS:-120} \
    "$BENCH/harness/run_agent.sh" "$run" < /dev/null
agent_status=$?
set -e
echo "agent phase exited $agent_status"

fail=0
check() {
    if eval "$2"; then
        echo "  ok   $1"
    else
        echo "  FAIL $1" >&2
        fail=1
    fi
}

echo "== assertions =="
check "run_meta.json exists" "[[ -f '$dir/run_meta.json' ]]"
check "run_meta.json names task=$task" \
    "[[ \$(python3 -c \"import json;print(json.load(open('$dir/run_meta.json'))['task'])\" 2>/dev/null) == '$task' ]]"
check "agent_stats.json exists and parses" \
    "python3 -c \"import json;json.load(open('$dir/workspace/agent_stats.json'))\" 2>/dev/null"
check "agent_stats.json records a stop_reason" \
    "[[ -n \$(python3 -c \"import json;print(json.load(open('$dir/workspace/agent_stats.json')).get('stop_reason') or '')\" 2>/dev/null) ]]"
check "the stall guard is armed" \
    "python3 -c \"import json,sys;d=json.load(open('$dir/workspace/agent_stats.json'));sys.exit(0 if d.get('budget_tool_stall_seconds') else 1)\" 2>/dev/null"
check "the task prompt was staged" "[[ -f '$dir/workspace/PROMPT.md' ]]"
check "run_meta.json records the agent exit status" \
    "python3 -c \"import json,sys;d=json.load(open('$dir/run_meta.json'));sys.exit(0 if 'agent_exit_status' in d else 1)\" 2>/dev/null"
check "the prompt states no budget" \
    "grep -q 'There is no time or token budget' '$dir/workspace/PROMPT.md'"

if [[ $fail == 0 ]]; then
    echo "== smoke test PASSED ($run) =="
else
    echo "== smoke test FAILED — do not launch a pack ($run) ==" >&2
fi
exit "$fail"
