#!/usr/bin/env bash
# All-in-one convenience wrapper: run_agent.sh then run_verify.sh, on a
# single machine. This is back-compat for the old one-shot behavior.
#
# The default SPLIT flow (agent locally, verify on the cluster) is instead:
#   run_agent.sh <name>   (local)  ->  upload.sh <name>  ->  run_verify.sh <name>  (cluster)
#
# Usage:
#   ./benchmark/harness/run.sh <run-name> [model]
#   MAX_TOKENS=500000 MAX_SECONDS=900 MODEL=haiku ./benchmark/harness/run.sh quick-run
#   CONFIG=benchmark/configs/sonnet-5.sh ./benchmark/harness/run.sh          # config file
#
# Every knob below is read from the environment, so a config file (see
# benchmark/configs/) only needs to `export` the ones it wants to change.
# Precedence: positional args > CONFIG file > current environment > defaults.
#
# Auth: export ANTHROPIC_API_KEY, or CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`),
# or the provider-specific key for your HARNESS (OPENAI_API_KEY / OPENROUTER_API_KEY / ZHIPUAI_API_KEY).
# Container engine: podman by default; ENGINE=docker to switch.
set -euo pipefail

# Optional config file (a shell script that exports RUN_NAME/MODEL/MAX_TOKENS/...).
if [[ -n "${CONFIG:-}" ]]; then
    [[ -f "$CONFIG" ]] || { echo "error: CONFIG file '$CONFIG' not found" >&2; exit 1; }
    # shellcheck disable=SC1090
    source "$CONFIG"
fi

RUN_NAME=${1:-${RUN_NAME:-}}
MODEL=${2:-${MODEL:-}}
[[ -n "$RUN_NAME" ]] || { echo "usage: run.sh <run-name> [model]   (or set RUN_NAME / CONFIG)" >&2; exit 1; }

if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" \
   && -z "${OPENAI_API_KEY:-}" && -z "${OPENROUTER_API_KEY:-}" && -z "${ZHIPUAI_API_KEY:-}" ]]; then
    echo "error: set ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / OPENAI_API_KEY / OPENROUTER_API_KEY / ZHIPUAI_API_KEY" >&2
    exit 1
fi

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "== full run: agent (local) + verify (this machine) =="
"$BENCH/harness/run_agent.sh" "$RUN_NAME" "$MODEL"
"$BENCH/harness/run_verify.sh" "$RUN_NAME"
