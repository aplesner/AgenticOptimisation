#!/usr/bin/env bash
# Config: DeepSeek V4 Flash 0731 via pi harness (OpenRouter), 100k output tokens, 10 min budget.
# Harness: pi | Provider: openrouter | Auth: OPENROUTER_API_KEY
#
# Matches the '*-pi' tier of the main vMF rvs leaderboard (EFFORT=high,
# 100k tokens, 600 s) so the resulting row is comparable to that pack.
#
# Usage:  ./benchmark/configs/deepseek-v4-flash-0731-pi.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="deepseek/deepseek-v4-flash-0731"
export PROVIDER="openrouter"
export EFFORT="high"           # reasoning effort: low|medium|high|xhigh|max (pi -> --thinking)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="rvs"

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=deepseek-v4-flash-0731-pi}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
