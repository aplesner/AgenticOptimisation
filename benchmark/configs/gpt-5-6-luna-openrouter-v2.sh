#!/usr/bin/env bash
# v2 config: gpt-5.6-luna via pi routed through OpenRouter, UNBUDGETED.
# Harness: pi |  Provider: openrouter | Auth: OPENROUTER_API_KEY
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
# Usage:  TASK=lfilter ./benchmark/configs/gpt-5-6-luna-openrouter-v2.sh <run-name>
set -euo pipefail

# Every knob below is `${VAR:-default}`, not a bare assignment. run_agent.sh
# sources this file AFTER the environment, so a bare assignment silently wins
# over an explicit override -- which is how a 35-task sweep once became 35 runs
# of the same task, and how a 120 s smoke test once launched with a 2 h clock.
# ROUTE: OpenRouter, not native OpenAI, and that is deliberate. On 2026-08-10
# OpenAI's streaming Responses API truncated every request that combined a
# large context with reasoning effort medium or high -- measured 0/2 at high,
# 0/2 at medium, 2/2 at low, and 3/3 clean at high with no reasoning at all.
# pi reports this as "stream ended before a terminal response event", and it
# killed every luna agent session within 2-3 minutes. The same model, effort
# and context through OpenRouter completed 4/4. Routing here preserves
# EFFORT=high; the alternative (dropping to low) would have changed what the
# benchmark measures. Re-test the native route before assuming it is still
# broken -- across all v1 runs it was 0 errors in 37, and OpenRouter was the
# flakier of the two.
export HARNESS="pi"
export MODEL="openai/gpt-5.6-luna"
export PROVIDER="openrouter"   # reads OPENROUTER_API_KEY
export EFFORT="${EFFORT:-high}"
export MAX_TOKENS="${MAX_TOKENS:-400000}"       # runaway guard, not a budget
export MAX_SECONDS="${MAX_SECONDS:-7200}"        # runaway guard, not a budget
export TOOL_STALL_SECONDS="${TOOL_STALL_SECONDS:-600}"  # kill one hung tool call, let the model recover
export MAX_TOOL_STALLS="${MAX_TOOL_STALLS:-25}"
export SANDBOX="host"          # pi CLI is not baked into the benchmark image
export TASK="${TASK:-rvs}"

: "${RUN_NAME:=gpt-5-6-luna-openrouter-v2}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    RUN_NAME="${1:-$RUN_NAME}"
    exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/harness/run_agent.sh" "$RUN_NAME"
fi
