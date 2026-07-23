#!/usr/bin/env bash
# Agent phase only (no verify, no leaderboard):
#   1. build the container image (SANDBOX=container only, skipped if already built... actually always ensures it's present)
#   2. run the agent on the task under token/time budgets
#
# This is the default LOCAL step of the split pipeline: run the agent here,
# then `upload.sh` the run bundle to the cluster and `run_verify.sh` there.
# (Use `run.sh` instead for the old all-in-one single-machine behavior.)
#
# Usage:
#   ./benchmark/harness/run_agent.sh <run-name> [model]
#   MAX_TOKENS=500000 MAX_SECONDS=900 MODEL=haiku ./benchmark/harness/run_agent.sh quick-run
#   CONFIG=benchmark/configs/sonnet-5.sh ./benchmark/harness/run_agent.sh          # config file
#   SANDBOX=host ./benchmark/harness/run_agent.sh quick-run   # run agent_runner.py directly on host
#
# Every knob below is read from the environment, so a config file (see
# benchmark/configs/) only needs to `export` the ones it wants to change.
# Precedence: positional args > CONFIG file > current environment > defaults.
#
# Auth (forwarded to the agent phase, whichever are set):
#   ANTHROPIC_API_KEY, CLAUDE_CODE_OAUTH_TOKEN, OPENAI_API_KEY,
#   OPENROUTER_API_KEY, ZHIPUAI_API_KEY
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
[[ -n "$RUN_NAME" ]] || { echo "usage: run_agent.sh <run-name> [model]   (or set RUN_NAME / CONFIG)" >&2; exit 1; }

HARNESS=${HARNESS:-claude-code}
TASK=${TASK:-rvs}
PROVIDER=${PROVIDER:-}
EFFORT=${EFFORT:-}
MAX_TOKENS=${MAX_TOKENS:-1000000}
MAX_SECONDS=${MAX_SECONDS:-1800}
GRACE_SECONDS=${GRACE_SECONDS:-}
SANDBOX=${SANDBOX:-container}
MEMORY=${MEMORY:-8g}
CPUS=${CPUS:-4}
ENGINE=${ENGINE:-podman}
IMG=${IMG:-agentic-opt-bench}

echo "config: run=$RUN_NAME task=$TASK harness=$HARNESS model=${MODEL:-<default>} provider=${PROVIDER:-<unset>} effort=${EFFORT:-<model-default>} tokens=$MAX_TOKENS seconds=$MAX_SECONDS grace=${GRACE_SECONDS:-<default>} sandbox=$SANDBOX mem=$MEMORY cpus=$CPUS engine=$ENGINE"

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BENCH/.." && pwd)"
RUN_DIR="$BENCH/runs/$RUN_NAME"
WS="$RUN_DIR/workspace"

PROMPT_SRC="$BENCH/task/$TASK/PROMPT.md"
[[ -f "$PROMPT_SRC" ]] || { echo "error: unknown TASK '$TASK' — no prompt at $PROMPT_SRC (expected one of: rvs logpdf pdf entropy fit)" >&2; exit 1; }

if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" \
   && -z "${OPENAI_API_KEY:-}" && -z "${OPENROUTER_API_KEY:-}" && -z "${ZHIPUAI_API_KEY:-}" ]]; then
    echo "warning: no provider auth env is set (ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / OPENAI_API_KEY / OPENROUTER_API_KEY / ZHIPUAI_API_KEY) — continuing, since HARNESS=$HARNESS may source credentials another way" >&2
fi
if [[ -e "$WS" ]]; then
    echo "error: $WS already exists — pick a new run name" >&2
    exit 1
fi

mkdir -p "$WS"
cp "$REPO/original/multivariate.py" "$WS/multivariate.py"
cp "$PROMPT_SRC" "$WS/PROMPT.md"

if [[ "$SANDBOX" == "container" ]]; then
    echo "== [1/2] building image =="
    "$ENGINE" build -q -t "$IMG" -f "$BENCH/Dockerfile" "$REPO"

    echo "== [2/2] agent phase (budget: $MAX_TOKENS output tokens, ${MAX_SECONDS}s, sandbox=container) =="
    "$ENGINE" run --rm \
        --memory="$MEMORY" --memory-swap="$MEMORY" --cpus="$CPUS" --pids-limit=1024 \
        -e ANTHROPIC_API_KEY -e CLAUDE_CODE_OAUTH_TOKEN \
        -e OPENAI_API_KEY -e OPENROUTER_API_KEY -e ZHIPUAI_API_KEY \
        -v "$WS":/workspace \
        "$IMG" \
        python3 /bench/harness/agent_runner.py \
            --harness "$HARNESS" \
            --prompt-file /workspace/PROMPT.md \
            --max-output-tokens "$MAX_TOKENS" \
            --max-seconds "$MAX_SECONDS" \
            --stats-out /workspace/agent_stats.json \
            ${MODEL:+--model "$MODEL"} \
            ${EFFORT:+--effort "$EFFORT"} \
            ${PROVIDER:+--provider "$PROVIDER"} \
            ${GRACE_SECONDS:+--grace-seconds "$GRACE_SECONDS"} \
        | tee "$RUN_DIR/agent.log"
elif [[ "$SANDBOX" == "host" ]]; then
    echo "############################################################################" >&2
    echo "# WARNING: SANDBOX=host runs '$HARNESS' DIRECTLY ON THIS HOST with permission" >&2
    echo "# and sandbox checks DISABLED, and with NO memory/cpu/network limits. The" >&2
    echo "# agent can read/write your filesystem and run arbitrary commands here." >&2
    echo "# Use SANDBOX=container unless you fully trust this run." >&2
    echo "############################################################################" >&2
    echo "== [1/1] agent phase (budget: $MAX_TOKENS output tokens, ${MAX_SECONDS}s, sandbox=host) =="
    python3 "$BENCH/harness/agent_runner.py" \
        --harness "$HARNESS" \
        --workdir "$WS" \
        --prompt-file "$WS/PROMPT.md" \
        --max-output-tokens "$MAX_TOKENS" \
        --max-seconds "$MAX_SECONDS" \
        --stats-out "$WS/agent_stats.json" \
        ${MODEL:+--model "$MODEL"} \
        ${EFFORT:+--effort "$EFFORT"} \
        ${PROVIDER:+--provider "$PROVIDER"} \
        ${GRACE_SECONDS:+--grace-seconds "$GRACE_SECONDS"} \
    | tee "$RUN_DIR/agent.log"
else
    echo "error: SANDBOX must be 'container' or 'host' (got '$SANDBOX')" >&2
    exit 1
fi

python3 - "$RUN_DIR/run_meta.json" "$RUN_NAME" "$HARNESS" "${MODEL:-}" "${EFFORT:-}" "${PROVIDER:-}" "$MAX_TOKENS" "$MAX_SECONDS" "$SANDBOX" "$REPO" "$TASK" <<'PYEOF'
import json, subprocess, sys, datetime

out, run_name, harness, model, effort, provider, max_tokens, max_seconds, sandbox, repo, task = sys.argv[1:12]
try:
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip()
except Exception:
    git_commit = None

meta = {
    "run_name": run_name,
    "task": task,
    "harness": harness,
    "model": model or None,
    "effort": effort or None,
    "provider": provider or None,
    "max_tokens": int(max_tokens),
    "max_seconds": int(max_seconds),
    "sandbox": sandbox,
    "git_commit": git_commit,
    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
with open(out, "w") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PYEOF

echo "== done =="
echo "run bundle: $RUN_DIR"
echo "next steps:"
echo "  ship it to the cluster:   ./benchmark/harness/upload.sh $RUN_NAME"
echo "  verify locally instead:   ./benchmark/harness/run_verify.sh $RUN_NAME"
