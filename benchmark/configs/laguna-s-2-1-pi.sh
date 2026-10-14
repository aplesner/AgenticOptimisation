#!/usr/bin/env bash
# Poolside Laguna S 2.1 via Pi/OpenRouter, 10-minute benchmark budget.
# The OpenRouter account's privacy policy must permit the available Poolside
# endpoint, otherwise OpenRouter returns a data-policy 404 before inference.
# Usage: ./benchmark/configs/laguna-s-2-1-pi.sh [run-name]
set -euo pipefail

export HARNESS="pi"
export MODEL="poolside/laguna-s-2.1"
export PROVIDER="openrouter"
export EFFORT="high"
export MAX_TOKENS=100000
export MAX_SECONDS=600
export SANDBOX="host"
export TASK="multinomial-cov"

: "${RUN_NAME:=laguna-s-2-1-pi__multinomial-cov}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
