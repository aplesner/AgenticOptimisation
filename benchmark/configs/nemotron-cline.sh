#!/usr/bin/env bash
# Config: Nemotron 3 Ultra 550B A55B via cline harness (OpenRouter), 100k output tokens, 10 minute wall-clock budget.
# Harness: cline | Provider: openrouter | Auth: OPENROUTER_API_KEY
#
# SCAFFOLD: the cline CLI is not installed or wired in agent_runner.py yet;
# this run will fail at the agent step until that is done.
#
# Usage:  ./benchmark/configs/nemotron-cline.sh [run-name]
set -euo pipefail

export HARNESS="cline"
export MODEL="nvidia/nemotron-3-ultra-550b-a55b"
export PROVIDER="openrouter"    # informational: which API this model is billed/routed through
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="host"           # cline CLI is not yet baked into the benchmark image

# Other knobs (uncomment to change): MEMORY, CPUS, ENGINE, IMG
# export MEMORY=8g
# export CPUS=4

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=nemotron-cline-100k}"   # default run name (used when sourced via CONFIG=)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"   # positional arg wins on direct execution
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
