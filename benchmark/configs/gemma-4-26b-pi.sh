#!/usr/bin/env bash
# Config: google/gemma-4-26b-a4b-it via pi harness (OpenRouter), 100k output tokens, 10 min budget.
# Harness: pi | Provider: openrouter | Auth: OPENROUTER_API_KEY
#
# Usage:  ./benchmark/configs/gemma-4-26b-pi.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="google/gemma-4-26b-a4b-it"
export PROVIDER="openrouter"    # informational: which API this model is billed/routed through
export EFFORT="high"        # reasoning effort: low|medium|high|xhigh|max (pi -> --thinking)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="host"           # pi CLI is not yet baked into the benchmark image

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=gemma-4-26b-pi-100k}"   # default run name (used when sourced via CONFIG=)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"   # positional arg wins on direct execution
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
