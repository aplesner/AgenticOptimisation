#!/usr/bin/env python3
"""Run a coding-agent CLI on the benchmark task under output-token and
wall-clock budgets.

Supports multiple agent "harnesses" via ``--harness`` (default
``claude-code``). Each harness gets its own command line (``build_cmd``) and
its own JSONL event parser (``parse_event``); everything else — budget
enforcement, reasoning/tool wall-time accounting, the stats dict, and the
final summary — is shared and identical across harnesses.

For claude-code: spawns ``claude -p`` with ``--output-format stream-json``,
sums output tokens across assistant messages as they stream by, and kills the
process group the moment either budget is exceeded. For codex: spawns
``codex exec --json`` and parses its JSONL defensively (schema varies by
version); the wall-clock budget is the authoritative kill for codex since
token accounting there is best-effort only.

Whatever the agent has written to the workspace by the time it's killed (or
finishes) is what gets verified. Writes an ``agent_stats.json`` with tokens
used, wall time, and stop reason.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

HARNESSES = ["claude-code", "codex", "zcode", "pi", "cline"]


def _clip(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _result_snippet(content, max_lines, max_chars):
    """Flatten a tool_result content field to a short preview."""
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                parts.append(b.get("text") or b.get("content") or "")
            else:
                parts.append(str(b))
        content = "\n".join(p for p in parts if p)
    content = str(content or "").strip()
    if not content:
        return ""
    lines = content.splitlines()
    shown = lines[:max_lines]
    out = "\n".join("       │ " + _clip(ln, max_chars) for ln in shown)
    if len(lines) > max_lines:
        out += f"\n       │ … (+{len(lines) - max_lines} more lines)"
    return out


def _summarize_tool(name, inp):
    inp = inp or {}
    if name == "Bash":
        cmd = inp.get("command", "")
        desc = inp.get("description")
        tag = "test run" if any(k in cmd for k in ("pytest", "test", "verify",
                                                    "python", "python3")) else "shell"
        return f"Bash ({tag}): {_clip(cmd, 160)}"
    if name in ("Write", "Edit", "Read", "NotebookEdit"):
        return f"{name}: {inp.get('file_path', '')}"
    if name in ("Grep", "Glob"):
        return f"{name}: {inp.get('pattern', '')}"
    keys = ", ".join(f"{k}={_clip(v, 40)}" for k, v in list(inp.items())[:3])
    return f"{name}: {keys}"


# --------------------------------------------------------------------------
# Harness dispatch: build_cmd() constructs the argv, parse_event() updates
# stats live and prints a display line for one JSONL event. Adding a new
# harness means adding one branch to each.
# --------------------------------------------------------------------------

def build_cmd(harness, prompt, args):
    """Build the subprocess argv for the given harness.

    Raises RuntimeError for harnesses that aren't wired up yet.
    """
    if harness == "claude-code":
        cmd = ["claude", "-p", prompt,
               "--output-format", "stream-json", "--verbose",
               "--dangerously-skip-permissions"]
        if args.model:
            cmd += ["--model", args.model]
        if args.effort:
            cmd += ["--effort", args.effort]
        return cmd

    if harness == "codex":
        cmd = ["codex", "exec", prompt, "--json"]
        if args.model:
            cmd += ["-m", args.model]
        # --effort does not apply to codex; args.effort is intentionally ignored.
        cmd += ["-C", args.workdir,
                "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
                "--output-last-message",
                os.path.join(args.workdir, "codex_last.txt")]
        return cmd

    if harness in ("zcode", "pi", "cline"):
        raise RuntimeError(
            f"harness '{harness}' is not wired yet: install its CLI and "
            f"implement build_cmd/parse in agent_runner.py")

    raise RuntimeError(f"unknown harness '{harness}'")


def _codex_type_string(evt):
    """codex events sometimes carry their real subtype nested under
    ``item``/``turn`` (e.g. {"type": "item.completed", "item": {"type":
    "agent_message", ...}}) rather than at the top level. Combine both so
    substring classification below sees whichever is populated.
    """
    etype = evt.get("type") or ""
    nested = ""
    for key in ("item", "turn"):
        sub = evt.get(key)
        if isinstance(sub, dict):
            nested += " " + str(sub.get("type") or "")
    return (etype + nested).lower()


def event_phase(harness, etype, evt):
    """Classify an event as 'reasoning' (model generating) or 'tool'
    (something executing), for wall-clock gap accounting. Returns None for
    events that don't cleanly attribute to either (e.g. system/result events)
    — the clock still advances but the gap isn't attributed anywhere.
    """
    if harness == "claude-code":
        if etype == "assistant":
            return "reasoning"
        if etype == "user":
            return "tool"
        return None
    # codex (and any other JSONL harness): event/item-type naming isn't
    # guaranteed across versions, so classify generically by substring.
    et = _codex_type_string(evt)
    if any(k in et for k in ("agent_message", "message", "reasoning", "thinking")):
        return "reasoning"
    if any(k in et for k in ("command", "exec", "file", "patch", "tool")):
        return "tool"
    return None


def _parse_event_claude_code(evt, etype, stats, emit, args):
    """Existing claude-code stream-json parsing, kept verbatim. Returns True
    once the live output-token estimate has hit the budget.
    """
    if etype == "assistant":
        usage = evt.get("message", {}).get("usage", {}) or {}
        # Unreliable mid-stream placeholders; used only as a live budget signal.
        stats["output_tokens_live_estimate"] += usage.get("output_tokens", 0)
        stats["assistant_messages"] += 1
        for block in evt.get("message", {}).get("content", []) or []:
            bt = block.get("type")
            if bt == "text" and block.get("text", "").strip():
                emit("💬", _clip(block["text"], args.max_chars))
            elif bt == "thinking" and args.show_thinking:
                emit("🤔", "(thinking)",
                     _clip(block.get("thinking", ""), args.max_chars))
            elif bt == "tool_use":
                stats["tool_calls"] += 1
                emit("🔧", _summarize_tool(block.get("name"),
                                           block.get("input")))
        # Live token signal is only a lower-bound estimate; the authoritative
        # count comes from the result event. The wall-clock budget is reliable.
        return stats["output_tokens_live_estimate"] >= args.max_output_tokens

    elif etype == "user":
        for block in evt.get("message", {}).get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                snippet = _result_snippet(block.get("content"),
                                          args.result_lines, args.max_chars)
                tag = "⚠️ result (error)" if block.get("is_error") else "↳ result"
                emit(tag)
                if snippet and not args.quiet:
                    print(snippet, flush=True)
        return False

    elif etype == "result":
        stats["result_subtype"] = evt.get("subtype")
        stats["num_turns"] = evt.get("num_turns")
        # Authoritative token/cost totals live in the final result event.
        usage = evt.get("usage", {}) or {}
        result_out = usage.get("output_tokens")
        stats["output_tokens"] = (
            result_out if result_out is not None
            else stats["output_tokens_live_estimate"])
        stats["tokens_source"] = (
            "result_event" if result_out is not None else "live_sum_fallback")
        stats["input_tokens"] = usage.get("input_tokens", 0)
        stats["cache_creation_input_tokens"] = \
            usage.get("cache_creation_input_tokens", 0)
        stats["cache_read_input_tokens"] = \
            usage.get("cache_read_input_tokens", 0)
        stats["total_cost_usd"] = evt.get("total_cost_usd")
        return False

    return False


def _find_usage_dict(obj, _depth=0):
    """Recursively search an arbitrary JSON value for a dict containing an
    'output_tokens' key. Codex's usage object can appear at the top level of
    an event or nested inside 'item'/'turn'/etc.; depth-limited to stay cheap
    and to never loop forever on an odd shape.
    """
    if _depth > 6:
        return None
    if isinstance(obj, dict):
        if isinstance(obj.get("output_tokens"), (int, float)):
            return obj
        for v in obj.values():
            found = _find_usage_dict(v, _depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_usage_dict(v, _depth + 1)
            if found is not None:
                return found
    return None


def _parse_event_codex(evt, etype, stats, emit, args):
    """Best-effort parse of a `codex exec --json` event.

    codex's JSONL schema varies by version, so every access here is
    defensive and never raises. Token accounting is a live estimate only —
    the wall-clock budget kill (enforced generically in main()) is what's
    actually authoritative for codex, not this parser.
    """
    et = _codex_type_string(evt)

    # --- token accounting ---------------------------------------------------
    try:
        usage = _find_usage_dict(evt)
        out_tok = usage.get("output_tokens") if usage else None
        if isinstance(out_tok, (int, float)):
            prev = stats.get("_codex_last_usage", 0)
            # Heuristic: if non-decreasing, treat it as a cumulative running
            # total and add only the delta; if it dropped, a new turn/counter
            # reset started, so add the raw value as a fresh per-turn amount.
            delta = (out_tok - prev) if out_tok >= prev else out_tok
            stats["output_tokens_live_estimate"] += int(delta)
            stats["_codex_last_usage"] = out_tok
            stats["_codex_saw_usage"] = True
    except Exception:
        pass

    # --- display --------------------------------------------------------
    try:
        item = evt.get("item") if isinstance(evt.get("item"), dict) else {}
        if "agent_message" in et or "message" in et:
            text = item.get("text") or evt.get("text") or evt.get("message")
            if text and str(text).strip():
                emit("💬", _clip(text, args.max_chars))
        elif "reasoning" in et or "thinking" in et:
            if args.show_thinking:
                text = item.get("text") or evt.get("text") or evt.get("reasoning")
                emit("🤔", "(thinking)", _clip(text or "", args.max_chars))
        elif any(k in et for k in ("command", "exec", "file", "patch", "tool")):
            stats["tool_calls"] += 1
            detail = (item.get("command") or item.get("path") or
                      item.get("name") or evt.get("command") or "")
            if isinstance(detail, list):
                detail = " ".join(str(d) for d in detail)
            emit("🔧", _clip(f"{etype}: {detail}", args.max_chars))
    except Exception:
        pass

    return stats["output_tokens_live_estimate"] >= args.max_output_tokens


def parse_event(harness, evt, etype, stats, emit, args):
    """Update stats and print a display line for one JSONL event. Returns
    True once the live output-token estimate has hit the budget (the caller
    kills the agent and stops reading).
    """
    if harness == "claude-code":
        return _parse_event_claude_code(evt, etype, stats, emit, args)
    if harness == "codex":
        return _parse_event_codex(evt, etype, stats, emit, args)
    # zcode/pi/cline: build_cmd() raises before we ever get here.
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--harness", default="claude-code", choices=HARNESSES,
                   help="which coding-agent CLI to drive")
    p.add_argument("--workdir", default="/workspace")
    p.add_argument("--model", default=None)
    p.add_argument("--effort", default=None,
                   choices=["low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort level passed to `claude --effort`; "
                        "if omitted the model default is used (high for Sonnet 5 / 4.6); "
                        "not supported by codex, where it is ignored")
    p.add_argument("--max-output-tokens", type=int, default=1_000_000)
    p.add_argument("--max-seconds", type=int, default=1800)
    p.add_argument("--stats-out", default="/workspace/agent_stats.json")
    p.add_argument("--quiet", action="store_true",
                   help="only print budget/summary lines, not the agent trace")
    p.add_argument("--show-thinking", action="store_true",
                   help="print a one-line preview of each thinking block")
    p.add_argument("--max-chars", type=int, default=280,
                   help="truncation width for streamed text/commands")
    p.add_argument("--result-lines", type=int, default=6,
                   help="lines of each tool result to preview")
    args = p.parse_args()

    with open(args.prompt_file) as f:
        prompt = f.read()

    cmd = build_cmd(args.harness, prompt, args)

    stats = {
        "harness": args.harness,
        "model": args.model or "default",
        "reasoning_effort": args.effort or "model-default (high)",
        "budget_output_tokens": args.max_output_tokens,
        "budget_seconds": args.max_seconds,
        # Authoritative token/cost fields (populated from the final result event).
        "output_tokens": 0,
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "total_cost_usd": None,
        "tokens_source": None,
        # Best-effort live budget signal (sum of unreliable mid-stream placeholders).
        "output_tokens_live_estimate": 0,
        # Wall-time reasoning-vs-tool accounting (proxy for reasoning effort).
        "reasoning_seconds": 0.0,
        "tool_seconds": 0.0,
        "reasoning_fraction": None,
        # Anthropic's usage object folds thinking tokens into output_tokens, so we
        # cannot split them out; reasoning_seconds is the time-based proxy while
        # total_cost_usd / output_tokens are the cost-grounded ground truth.
        "reasoning_tokens": None,
        "assistant_messages": 0,
        "stop_reason": "completed",
    }
    start = time.monotonic()

    stderr_log = open(os.path.join(args.workdir, "agent_stderr.log"), "w")
    proc = subprocess.Popen(cmd, cwd=args.workdir,
                            stdout=subprocess.PIPE,
                            stderr=stderr_log,
                            text=True, start_new_session=True)

    def kill(reason):
        if stats["stop_reason"] == "completed":
            stats["stop_reason"] = reason
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except OSError:
                return
            for _ in range(50):  # up to ~5s for graceful exit before escalating
                if proc.poll() is not None:
                    return
                time.sleep(0.1)

    timer = threading.Timer(args.max_seconds, kill, args=("time_budget_exceeded",))
    timer.daemon = True
    timer.start()

    stats["tool_calls"] = 0

    def stamp():
        el = int(time.monotonic() - start)
        tok = stats["output_tokens_live_estimate"]
        tok_s = f"{tok / 1000:.1f}k" if tok >= 1000 else str(tok)
        return f"[{el // 60:02d}:{el % 60:02d} {tok_s} tok]"

    def emit(*parts):
        if not args.quiet:
            print(stamp(), *parts, flush=True)

    # Track the gap between successive events and attribute it to model reasoning
    # or tool execution, per event_phase() (harness-specific event-type mapping).
    last_event_time = time.monotonic()

    try:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = evt.get("type")

            now = time.monotonic()
            gap = now - last_event_time
            last_event_time = now
            phase = event_phase(args.harness, etype, evt)
            if phase == "reasoning":
                stats["reasoning_seconds"] += gap
            elif phase == "tool":
                stats["tool_seconds"] += gap
            # Events that don't map to either phase still advance the clock
            # but the gap isn't attributed anywhere.

            if parse_event(args.harness, evt, etype, stats, emit, args):
                print(f"{stamp()} [runner] output-token budget exhausted "
                      f"({stats['output_tokens_live_estimate']}) — stopping agent",
                      flush=True)
                kill("token_budget_exceeded")
                break

        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        kill("hang_after_close")
    finally:
        timer.cancel()

    stats["wall_seconds"] = round(time.monotonic() - start, 1)
    stats["exit_code"] = proc.returncode

    # codex reports tokens only through best-effort JSONL scanning; if we ever
    # saw a usage object, treat the live estimate as codex's authoritative count.
    if (args.harness == "codex" and stats["tokens_source"] is None
            and stats.get("_codex_saw_usage")):
        stats["output_tokens"] = stats["output_tokens_live_estimate"]
        stats["tokens_source"] = "codex_json"

    # If no result event arrived (e.g. the agent was killed, or the harness
    # never reports one), fall back to the live estimate so authoritative
    # fields still carry a best-effort value.
    if stats["tokens_source"] is None:
        stats["output_tokens"] = stats["output_tokens_live_estimate"]
        stats["tokens_source"] = "live_sum_fallback"

    stats["reasoning_seconds"] = round(stats["reasoning_seconds"], 1)
    stats["tool_seconds"] = round(stats["tool_seconds"], 1)
    total_active = stats["reasoning_seconds"] + stats["tool_seconds"]
    stats["reasoning_fraction"] = (
        round(stats["reasoning_seconds"] / total_active, 3) if total_active else None)

    # Strip internal bookkeeping keys (leading underscore) before persisting.
    stats_out = {k: v for k, v in stats.items() if not k.startswith("_")}
    with open(args.stats_out, "w") as f:
        json.dump(stats_out, f, indent=2)

    cost = stats["total_cost_usd"]
    cost_s = f"${cost:.2f}" if isinstance(cost, (int, float)) else "$?"
    print(f"[runner] done: {stats['stop_reason']} | "
          f"{stats['output_tokens']} out tok ({stats['tokens_source']}) | "
          f"{cost_s} | "
          f"reason {stats['reasoning_seconds']}s / tool {stats['tool_seconds']}s | "
          f"{stats['wall_seconds']}s | "
          f"{stats.get('num_turns', '?')} turns", flush=True)
    solution = os.path.join(args.workdir, "solution.py")
    print(f"[runner] solution.py {'present' if os.path.exists(solution) else 'MISSING'}",
          flush=True)


if __name__ == "__main__":
    main()
