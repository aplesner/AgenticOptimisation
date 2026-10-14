#!/usr/bin/env bash
# Config: DeepSeek V4 Flash 0731 via pi harness (OpenRouter), run until the
# model itself decides it is done.
#
# NOT COMPARABLE to any timed tier of the vMF rvs leaderboard. This answers one
# question only: what does deepseek produce when the budget is not what stops it?
#
# Budget history on this task -- it has never once ended on its own terms:
#   600 s  -> time_budget_exceeded at 600.0 s,  37k/100k tokens, WRONG (dim=2)
#   600 s  -> time_budget_exceeded at 600.0 s,  34k/100k tokens, WRONG (dim=2)
#   1800 s -> time_budget_exceeded at 1800.0 s, 67k/100k tokens, dim=2 FIXED
#
# Tool time went 220 s -> 173 s -> 1189 s across those three, so the extra
# budget was spent running and testing code, which is what caught the dim=2 bug.
# Both walls are raised here, not just the clock: at 1800 s it had burned 67% of
# its token budget, so a longer clock alone would simply have swapped one
# stop_reason for the other. A run that ends on stop_reason=completed is the
# goal; if it still reports a budget stop, the budget is still the binding
# constraint and these numbers should be raised again.
#
# Usage:  ./benchmark/configs/deepseek-v4-flash-0731-pi-uncapped.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="deepseek/deepseek-v4-flash-0731"
export PROVIDER="openrouter"
export EFFORT="high"           # reasoning effort: low|medium|high|xhigh|max (pi -> --thinking)
export MAX_TOKENS=400000       # 4x the standard cap; 67k was consumed at 1800 s
export MAX_SECONDS=7200        # 2 hours
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="rvs"

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=deepseek-v4-flash-0731-pi-uncapped}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
