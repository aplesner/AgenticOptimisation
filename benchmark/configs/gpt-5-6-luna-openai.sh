#!/usr/bin/env bash
# Config: gpt-5.6-luna via pi harness routed at the NATIVE OpenAI API (not
# OpenRouter), 100k output tokens, 10 min budget.
# Harness: pi | Provider: openai | Auth: OPENAI_API_KEY
#
# This is the designated driver config for benchmarking newly-added SciPy
# tasks. Verified 2026-08-05: `pi -p --provider openai --model gpt-5.6-luna`
# works with the current OPENAI_API_KEY, and a direct POST to
# https://api.openai.com/v1/responses returns HTTP 200 for this model. (An
# older note claiming this sk-proj key 401s on /v1/responses is stale.)
#
# The sibling `gpt-5-6-luna-pi.sh` is the same model routed through OpenRouter;
# keep both so a routing difference can be A/B'd.
#
# TASK defaults to rvs but is the knob you will usually override, e.g.
#   TASK=multinomial-cov ./benchmark/configs/gpt-5-6-luna-openai.sh my-run
#
# Usage:  ./benchmark/configs/gpt-5-6-luna-openai.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="gpt-5.6-luna"
export PROVIDER="openai"       # consumed by pi: `pi --provider openai`; reads OPENAI_API_KEY
export EFFORT="high"           # reasoning effort: low|medium|high|xhigh|max (pi -> --thinking)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="${TASK:-rvs}"

: "${RUN_NAME:=gpt-5-6-luna-openai}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
