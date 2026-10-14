#!/usr/bin/env bash
# v2 config: deepseek/deepseek-v4-flash-0731 via pi (OpenRouter), UNBUDGETED.
# Harness: pi | Provider: openrouter | Auth: OPENROUTER_API_KEY
#
# NOT COMPARABLE to any v1 row. v2 changes both the prompts (no budget is
# stated, and the "write a baseline early" pacing advice is gone) and the
# enforcement (below). Keep v1 and v2 in separate result directories and
# separate published tables.
#
# What "unbudgeted" means here. MAX_SECONDS and MAX_TOKENS are runaway guards,
# not budgets: they are set far above anything a healthy run consumes, the
# prompt does not mention them, and a run that hits one is a bug to
# investigate, not a result to report. The evidence they are slack: deepseek's
# uncapped v1 run ended on its own terms at 3377 s having used 46k of 400k
# tokens ($0.48). If a v2 run reports time_budget_exceeded or
# token_budget_exceeded, these numbers are still binding and must be raised.
#
# TOOL_STALL_SECONDS is what makes unbudgeted safe. Without it one hung tool
# call drains the whole clock and reports `time_budget_exceeded`, which is
# indistinguishable from a slow model -- the failure that cost deepseek three
# of four v1 runs. 600 s is far above any legitimate tool call here (agents
# run their own timing loops, which take minutes) and far below the guard.
#
# Usage:  TASK=lfilter ./benchmark/configs/deepseek/deepseek-v4-flash-0731-openai-v2.sh <run-name>
set -euo pipefail

# Every knob below is `${VAR:-default}`, not a bare assignment. run_agent.sh
# sources this file AFTER the environment, so a bare assignment silently wins
# over an explicit override -- which is how a 35-task sweep once became 35 runs
# of the same task, and how a 120 s smoke test once launched with a 2 h clock.
export HARNESS="pi"
export MODEL="deepseek/deepseek-v4-flash-0731"
export PROVIDER="openrouter"       # consumed by pi: `pi --provider openrouter`; reads OPENROUTER_API_KEY
export EFFORT="${EFFORT:-high}"
export MAX_TOKENS="${MAX_TOKENS:-400000}"       # runaway guard, not a budget
export MAX_SECONDS="${MAX_SECONDS:-7200}"        # runaway guard, not a budget
export TOOL_STALL_SECONDS="${TOOL_STALL_SECONDS:-600}"  # kill one hung tool call, let the model recover
export MAX_TOOL_STALLS="${MAX_TOOL_STALLS:-25}"
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="${TASK:-rvs}"

: "${RUN_NAME:=deepseek-v4-flash-0731-pi-v2}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
