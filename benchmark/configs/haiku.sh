#!/usr/bin/env bash
# Config: Claude Haiku 4.5 via claude-code harness, 100k output tokens, 10 minute wall-clock budget.
# Harness: claude-code | Provider: anthropic | Auth: ANTHROPIC_API_KEY (or CLAUDE_CODE_OAUTH_TOKEN)
# Usage:  ./benchmark/configs/haiku.sh [run-name]
set -euo pipefail

export HARNESS="claude-code"
export MODEL="claude-haiku-4-5"
export PROVIDER="anthropic"     # informational: which API this model is billed/routed through
export EFFORT="high"            # reasoning effort: low|medium|high|xhigh|max (default: high)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes
export SANDBOX="container"      # claude-code CLI is baked into the benchmark image

# Other knobs (uncomment to change): MEMORY, CPUS, ENGINE, IMG
# export MEMORY=8g
# export CPUS=4

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=haiku-100k}"   # default run name (used when sourced via CONFIG=)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"   # positional arg wins on direct execution
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
