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
# Stall guard: kill a single tool call that has run this long without
# returning, so the harness hands the model an error and the run continues.
# Keep it far above the slowest legitimate tool call — agents on this benchmark
# run their own timing loops, which take minutes. 0 disables it.
TOOL_STALL_SECONDS=${TOOL_STALL_SECONDS:-600}
MAX_TOOL_STALLS=${MAX_TOOL_STALLS:-25}
SANDBOX=${SANDBOX:-container}
MEMORY=${MEMORY:-8g}
CPUS=${CPUS:-4}
ENGINE=${ENGINE:-podman}
IMG=${IMG:-agentic-opt-bench}

echo "config: run=$RUN_NAME task=$TASK harness=$HARNESS model=${MODEL:-<default>} provider=${PROVIDER:-<unset>} effort=${EFFORT:-<model-default>} tokens=$MAX_TOKENS seconds=$MAX_SECONDS grace=${GRACE_SECONDS:-<default>} tool_stall=${TOOL_STALL_SECONDS}s sandbox=$SANDBOX mem=$MEMORY cpus=$CPUS engine=$ENGINE"

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BENCH/.." && pwd)"
RUN_DIR="$BENCH/runs/$RUN_NAME"
WS="$RUN_DIR/workspace"

PROMPT_SRC="$BENCH/task/$TASK/PROMPT.md"
[[ -f "$PROMPT_SRC" ]] || { echo "error: unknown TASK '$TASK' — no prompt at $PROMPT_SRC" >&2; exit 1; }

if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" \
   && -z "${OPENAI_API_KEY:-}" && -z "${OPENROUTER_API_KEY:-}" && -z "${ZHIPUAI_API_KEY:-}" ]]; then
    echo "warning: no provider auth env is set (ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / OPENAI_API_KEY / OPENROUTER_API_KEY / ZHIPUAI_API_KEY) — continuing, since HARNESS=$HARNESS may source credentials another way" >&2
fi
if [[ -e "$WS" ]]; then
    echo "error: $WS already exists — pick a new run name" >&2
    exit 1
fi

mkdir -p "$WS"
# Which pinned source file(s) does this task hand the agent? Tasks whose target
# lives outside scipy/stats/_multivariate.py declare their own sources in
# task/<task>/sources.txt (one filename per line, relative to original/).
# Without that file the historical behavior is preserved exactly: pin
# multivariate.py as multivariate.py. Do not change that default — the
# published results depend on it.
SOURCES_SPEC="$BENCH/task/$TASK/sources.txt"
if [[ -f "$SOURCES_SPEC" ]]; then
    while read -r src; do
        [[ -z "$src" || "$src" == \#* ]] && continue
        [[ -f "$REPO/original/$src" ]] || {
            echo "error: task '$TASK' wants pinned source '$src' but $REPO/original/$src does not exist" >&2
            exit 1
        }
        cp "$REPO/original/$src" "$WS/$src"
        echo "pinned source: $src"
    done < "$SOURCES_SPEC"
else
    cp "$REPO/original/multivariate.py" "$WS/multivariate.py"
fi
cp "$PROMPT_SRC" "$WS/PROMPT.md"

# The agent phase is allowed to fail without taking the run bundle with it.
# agent_runner.py exits 2 on a harness error -- which includes a transient
# upstream failure such as a Cloudflare 520 mid-run -- and under `set -e` that
# aborted this script before the run_meta.json write below, leaving a run that
# HAS a solution.py but no metadata. submit.sh cannot determine such a run's
# task, so it is unverifiable. Capture the status, always write the metadata,
# and propagate the status at the very end.
set +e
agent_status=0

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
            --tool-stall-seconds "$TOOL_STALL_SECONDS" \
            --max-tool-stalls "$MAX_TOOL_STALLS" \
        | tee "$RUN_DIR/agent.log"
    agent_status=${PIPESTATUS[0]}
elif [[ "$SANDBOX" == "host" ]]; then
    echo "############################################################################" >&2
    echo "# WARNING: SANDBOX=host runs '$HARNESS' DIRECTLY ON THIS HOST with permission" >&2
    echo "# and sandbox checks DISABLED, and with NO memory/cpu/network limits. The" >&2
    echo "# agent can read/write your filesystem and run arbitrary commands here." >&2
    echo "# Use SANDBOX=container unless you fully trust this run." >&2
    echo "############################################################################" >&2
    echo "== [1/1] agent phase (budget: $MAX_TOKENS output tokens, ${MAX_SECONDS}s, sandbox=host) =="
    # Give the agent the same thread budget it will be SCORED under. The
    # container branch already gets this from `--cpus`; the host branch had no
    # limit, so an agent benchmarking its own code on a 14-core laptop was
    # measuring under a parallelism the 4-core scoring node will never give it,
    # and could tune its threading to the wrong machine. The prompts now state
    # "4 cores" explicitly (Phase 2.3), so this makes the environment match the
    # claim. It also bounds what one agent can take when several run at once.
    export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" \
           MKL_NUM_THREADS="$CPUS" NUMEXPR_NUM_THREADS="$CPUS" \
           TORCH_NUM_THREADS="$CPUS"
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
        --tool-stall-seconds "$TOOL_STALL_SECONDS" \
        --max-tool-stalls "$MAX_TOOL_STALLS" \
    | tee "$RUN_DIR/agent.log"
    agent_status=${PIPESTATUS[0]}
else
    echo "error: SANDBOX must be 'container' or 'host' (got '$SANDBOX')" >&2
    exit 1
fi

if [[ $agent_status -ne 0 ]]; then
    echo "warning: agent phase exited $agent_status (harness error or kill) — " \
         "still writing the run bundle so the run stays verifiable" >&2
fi

# Reap agent-spawned strays (SANDBOX=host only; the container case is contained
# by the container). agent_runner.py already killpg's its own process group, but
# a child that starts its own session escapes that. Three such strays were found
# alive 15-30h after their runs ended, pinning a core each: they cost two runs
# (the agent's tool call blocked on a hung child until the wall-clock budget
# expired) and would silently inflate every timing the verifier takes afterwards.
#
# Signal: cwd is exactly this run's workspace. The runner has exited by now, so
# nothing legitimate is still sitting there. Scoped to this workspace and to the
# invoking user, never a path prefix, so a concurrent run is not touched.
if [[ "$SANDBOX" == "host" ]]; then
    # NOTE the trailing `|| true`: lsof exits 1 when it has nothing to report,
    # which is the NORMAL case here (no strays). Under `set -euo pipefail` that
    # non-zero status propagates out of the command substitution and aborts the
    # whole script -- silently skipping the run_meta.json write below, which
    # leaves the run unverifiable (the manifest then falls back to task=rvs).
    # Do not remove it.
    stray_pids=$(
        {
            ps -u "$(id -u)" -o pid= | tr -d ' ' | paste -sd, - | {
                read -r all_pids
                [[ -n "$all_pids" ]] || exit 0
                lsof -w -a -p "$all_pids" -d cwd -Fpn 2>/dev/null
            } | awk -v ws="$WS" -v self="$$" '
                /^p/ { pid = substr($0, 2) }
                /^n/ { if (substr($0, 2) == ws && pid != self) print pid }
            '
        } || true
    )
    if [[ -n "$stray_pids" ]]; then
        echo "== reaping agent-spawned strays still in $WS ==" >&2
        for pid in $stray_pids; do
            echo "   kill $pid ($(ps -o comm= -p "$pid" 2>/dev/null || echo '?'))" >&2
        done
        # shellcheck disable=SC2086
        kill $stray_pids 2>/dev/null || true
        sleep 2
        # shellcheck disable=SC2086
        kill -9 $stray_pids 2>/dev/null || true
    fi
fi

python3 - "$RUN_DIR/run_meta.json" "$RUN_NAME" "$HARNESS" "${MODEL:-}" "${EFFORT:-}" "${PROVIDER:-}" "$MAX_TOKENS" "$MAX_SECONDS" "$SANDBOX" "$REPO" "$TASK" "$agent_status" "$TOOL_STALL_SECONDS" <<'PYEOF'
import json, subprocess, sys, datetime

(out, run_name, harness, model, effort, provider, max_tokens, max_seconds,
 sandbox, repo, task, agent_status, tool_stall_seconds) = sys.argv[1:14]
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
    "tool_stall_seconds": int(tool_stall_seconds),
    # Non-zero means the agent phase itself failed (usually a transient
    # upstream API error). The bundle is still written; treat such a run as
    # suspect and prefer a retry over publishing it.
    "agent_exit_status": int(agent_status),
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

# Propagate the agent phase's status now that the bundle is safely on disk, so
# a caller (sweep.sh) can retry the run.
exit "$agent_status"
