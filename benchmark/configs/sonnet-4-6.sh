#!/usr/bin/env bash
# Config: Claude Sonnet 4.6 (older), 100k output tokens, 10 minute wall-clock budget.
# Usage:  ./benchmark/configs/sonnet-4-6.sh [run-name]
set -euo pipefail

export MODEL="claude-sonnet-4-6"
export EFFORT="high"            # reasoning effort: low|medium|high|xhigh|max (default: high)
export MAX_TOKENS=100000       # output-token budget
export MAX_SECONDS=600         # 10 minutes

# Other knobs (uncomment to change): MEMORY, CPUS, ENGINE, IMG
# export MEMORY=8g
# export CPUS=4

# Launch only when executed directly. When sourced (CONFIG=... ./harness/run_agent.sh),
# this file just exports the knobs above; run_agent.sh then does the launching.
: "${RUN_NAME:=sonnet-4-6-100k}"   # default run name (used when sourced via CONFIG=)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"   # positional arg wins on direct execution
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
