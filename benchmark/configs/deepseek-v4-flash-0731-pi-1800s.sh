#!/usr/bin/env bash
# Config: DeepSeek V4 Flash 0731 via pi harness (OpenRouter), 100k output tokens,
# 30 min budget.
#
# NOT COMPARABLE to the '*-pi' 600 s tier of the vMF rvs leaderboard. This is a
# deliberate budget probe, kept as its own row.
#
# Why it exists: both 600 s deepseek runs stopped on time_budget_exceeded at
# exactly 600.0 s wall while using only ~34-37k of their 100k output tokens, so
# time, not tokens, was the binding constraint. Both then failed correctness the
# same way -- a hand-rolled dim=2 sampler with KS p-values of exactly 0.0 on two
# of three projections, at every kappa. The open question is whether deepseek
# catches that bug itself given room to test, or whether it is a genuine
# blind spot. Only MAX_SECONDS differs from deepseek-v4-flash-0731-pi.sh.
#
# Usage:  ./benchmark/configs/deepseek-v4-flash-0731-pi-1800s.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="deepseek/deepseek-v4-flash-0731"
export PROVIDER="openrouter"
export EFFORT="high"           # reasoning effort: low|medium|high|xhigh|max (pi -> --thinking)
export MAX_TOKENS=100000       # output-token budget (unchanged; was never the binding limit)
export MAX_SECONDS=1800        # 30 minutes -- the one knob that differs
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="rvs"

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=deepseek-v4-flash-0731-pi-1800s}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
