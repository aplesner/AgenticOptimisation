#!/usr/bin/env bash
# Config: GPT-5.6 Terra via codex harness, routed through OpenRouter, 100k
# output tokens, 10 minute wall-clock budget.
# Harness: codex | Provider: openrouter | Auth: OPENROUTER_API_KEY (NOT OPENAI_API_KEY)
#
# codex is pointed at OpenRouter's Responses API (wire_api=responses) instead
# of talking to OpenAI directly, so GPT runs without a `codex login` — this
# sidesteps the direct-OpenAI 401 we hit. Set OPENROUTER_API_KEY before running.
#
# Usage:  ./benchmark/configs/gpt-5-6-terra.sh [run-name]
set -euo pipefail

export HARNESS="codex"
export MODEL="openai/gpt-5.6-terra"   # OpenRouter slug (note the openai/ prefix)
export PROVIDER="openrouter"          # selects codex's OpenRouter routing (see agent_runner.py --provider)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="container"      # codex CLI is baked into the benchmark image; OpenRouter is reachable
                                 # and OPENROUTER_API_KEY is forwarded into the container
# Note: EFFORT is claude-code-only; codex ignores it, so it is left unset here.

# Other knobs (uncomment to change): MEMORY, CPUS, ENGINE, IMG, GRACE_SECONDS
# export MEMORY=8g
# export CPUS=4

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=gpt-5-6-terra-100k}"   # default run name (used when sourced via CONFIG=)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"   # positional arg wins on direct execution
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
