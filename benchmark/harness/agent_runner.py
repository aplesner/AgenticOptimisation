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
token accounting there is best-effort only. For pi: spawns ``pi -p --mode
json`` and sums the authoritative per-message usage off each assistant
``message_end`` event. For cline: spawns ``cline --json`` and takes the
final ``run_result`` event's ``aggregateUsage`` as authoritative.

Whatever the agent has written to the workspace by the time it's killed (or
finishes) is what gets verified. Writes an ``agent_stats.json`` with tokens
used, wall time, and stop reason.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import threading
import time

HARNESSES = ["claude-code", "codex", "pi", "cline"]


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
        # --provider routes codex through OpenRouter's Responses API instead of
        # talking to OpenAI directly (bypasses a direct-OpenAI 401 when only an
        # OpenRouter key is configured). wire_api MUST be "responses" — codex
        # 0.141 removed "chat". Unset/"openai" leaves the native path unchanged.
        if getattr(args, "provider", None) == "openrouter":
            cmd += ["-c", "model_provider=openrouter",
                    "-c", 'model_providers.openrouter.name="OpenRouter"',
                    "-c", 'model_providers.openrouter.base_url="https://openrouter.ai/api/v1"',
                    "-c", 'model_providers.openrouter.env_key="OPENROUTER_API_KEY"',
                    "-c", 'model_providers.openrouter.wire_api="responses"']
        # --effort does not apply to codex; args.effort is intentionally ignored.
        cmd += ["-C", args.workdir,
                "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
                "--output-last-message",
                os.path.join(args.workdir, "codex_last.txt")]
        return cmd

    if harness == "pi":
        # pi does file ops in the process cwd (main() runs the subprocess
        # with cwd=args.workdir), so no workdir flag is needed. The provider
        # is the PROVIDER knob (default openrouter); pi picks up the matching
        # key from the environment automatically (OPENROUTER_API_KEY for
        # openrouter, ANTHROPIC_API_KEY for anthropic, etc.) — never put the
        # key on the command line.
        cmd = ["pi", "-p", "--mode", "json", "--no-session",
               "--provider", getattr(args, "provider", None) or "openrouter"]
        if args.model:
            cmd += ["--model", args.model]
        if args.effort:
            cmd += ["--thinking", args.effort]
        cmd += [prompt]
        return cmd

    if harness == "cline":
        cmd = ["cline", prompt, "--json", "--auto-approve", "true",
               "-c", args.workdir,
               "--data-dir", os.path.join(args.workdir, ".cline_data"),
               "-P", "openrouter"]
        if args.model:
            cmd += ["-m", args.model]
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if api_key:
            cmd += ["-k", api_key]
        if args.effort:
            # cline's --thinking levels don't line up 1:1 with ours; map the
            # two that differ and pass everything else through as-is.
            thinking_map = {"max": "xhigh", "minimal": "low"}
            cmd += ["--thinking", thinking_map.get(args.effort, args.effort)]
        # -t makes cline self-time-out at the budget and still emit its
        # final run_result event (authoritative usage) instead of just
        # getting SIGKILLed by our own timer.
        cmd += ["-t", str(args.max_seconds)]
        return cmd

    raise RuntimeError(f"unknown harness '{harness}'")


def _flatten_type_string(evt):
    """Best-effort flattening of an event's real type/subtype for substring
    classification. Different JSONL harnesses nest the meaningful subtype
    under different keys — codex: {"type": "item.completed", "item": {"type":
    "agent_message", ...}}; cline: {"type": "agent_event", "event": {"type":
    "content_end", "contentType": "text"}}; pi: {"type": "message_update",
    "assistantMessageEvent": {"type": "thinking_start"}, "message": {"role":
    ..., "content": [{"type": "tool_use"}, ...]}} — so combine all of them
    into one lowercase string callers can classify with simple substring
    checks regardless of harness.
    """
    etype = evt.get("type") or ""
    nested = ""
    for key in ("item", "turn", "event"):
        sub = evt.get(key)
        if isinstance(sub, dict):
            nested += " " + str(sub.get("type") or "")
            nested += " " + str(sub.get("contentType") or "")
    ame = evt.get("assistantMessageEvent")
    if isinstance(ame, dict):
        nested += " " + str(ame.get("type") or "")
    msg = evt.get("message")
    if isinstance(msg, dict):
        nested += " " + str(msg.get("role") or "")
        for block in msg.get("content") or []:
            if isinstance(block, dict):
                nested += " " + str(block.get("type") or "")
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
    # codex/pi/cline (and any other JSONL harness): event/item-type naming
    # isn't guaranteed across versions, so classify generically by substring.
    et = _flatten_type_string(evt)
    if any(k in et for k in ("agent_message", "message", "reasoning", "thinking", "text")):
        return "reasoning"
    if any(k in et for k in ("command", "exec", "file", "patch", "tool")):
        return "tool"
    return None


def tool_boundary(harness, etype, evt):
    """Return 'start' when a tool call begins executing, 'end' when it
    finishes, else None. Used only by the stall guard, never for accounting.

    pi is the case that matters and the case that is exact: it brackets every
    tool call with `tool_execution_start` / `tool_execution_end` top-level
    events. Measured behavior in between is total silence -- a 90 s `sleep`
    produced one `tool_execution_update` at t+0 and then nothing until the end
    event 90 s later -- so a stall can only be timed from the start event, and
    absence of output proves nothing on its own.
    """
    if harness == "pi":
        if etype == "tool_execution_start":
            return "start"
        if etype == "tool_execution_end":
            return "end"
        return None

    if harness == "claude-code":
        # No dedicated tool events: a tool_use block in an assistant message
        # starts one, and the tool_result in the following user message ends it.
        if etype == "assistant":
            for block in (evt.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    return "start"
        elif etype == "user":
            for block in (evt.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    return "end"
        return None

    if harness == "codex":
        # Best-effort: codex's item schema varies by version, so key off the
        # started/completed suffix of an item that looks like a tool.
        et = _flatten_type_string(evt)
        if not any(k in et for k in ("command", "exec", "patch", "tool")):
            return None
        if "started" in et:
            return "start"
        if "completed" in et or "failed" in et:
            return "end"
        return None

    # cline enforces its own timeout via `-t` and delegates to a hub daemon
    # whose children are not ours to reap; leave it alone.
    return None


def _descendants(pid):
    """Every transitive child of `pid`, excluding `pid` itself.

    Reads the full process table once and walks it, rather than shelling out
    per level, so the snapshot is consistent.
    """
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:
        return []
    children = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            child, parent = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(parent, []).append(child)
    found, queue = [], list(children.get(pid, []))
    while queue:
        p = queue.pop()
        if p in found or p == pid:
            continue
        found.append(p)
        queue.extend(children.get(p, []))
    return found


def _event_epoch(harness, evt):
    """Return the event's own wall-clock timestamp (epoch seconds) if it
    carries one, else None. cline stamps every event with an ISO-8601 'ts';
    using that instead of our read clock makes gap accounting robust to cline
    batching/buffering its JSONL through its hub daemon (which otherwise
    collapses read-clock gaps to ~0 and zeroes out the reasoning/tool split).
    """
    if harness == "cline":
        ts = evt.get("ts")
        if isinstance(ts, str):
            try:
                return datetime.datetime.fromisoformat(
                    ts.replace("Z", "+00:00")).timestamp()
            except ValueError:
                return None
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
    et = _flatten_type_string(evt)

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
        # True reasoning effort (best-effort): OpenAI Responses usage reports
        # reasoning tokens as a cumulative counter, so keep the max seen.
        if usage:
            rt = usage.get("reasoning_output_tokens")
            if rt is None:
                det = usage.get("output_tokens_details")
                rt = det.get("reasoning_tokens") if isinstance(det, dict) else None
            if isinstance(rt, (int, float)):
                stats["reasoning_tokens"] = max(stats.get("reasoning_tokens") or 0, int(rt))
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


def _parse_event_pi(evt, etype, stats, emit, args):
    """Parse one JSONL event from `pi -p --mode json`.

    Authoritative usage lives on assistant ``message_end`` events at
    ``message.usage`` — each one reports that message's own usage (not a
    cumulative running total), so we sum output/input/cache/cost across all
    of them as they arrive. Mid-stream ``message_update`` events always carry
    usage=0 and must not be counted. Display is deliberately minimal: pi
    streams a full partial message on every thinking/text delta, which is
    very noisy, so we only emit once per thinking block (on ``*_start``) and
    once per assistant message (on ``message_end``), not on every delta.
    """
    if etype == "message_update":
        ame = evt.get("assistantMessageEvent") or {}
        ame_type = str(ame.get("type") or "")
        if "tool" in ame_type and ame_type.endswith("_start"):
            stats["tool_calls"] += 1
            emit("🔧", _clip(ame_type, args.max_chars))
        elif ame_type == "thinking_start" and args.show_thinking:
            emit("🤔", "(thinking)")
        return stats["output_tokens_live_estimate"] >= args.max_output_tokens

    if etype == "message_end":
        msg = evt.get("message") or {}
        if msg.get("role") == "assistant":
            error_message = msg.get("errorMessage")
            if msg.get("stopReason") == "error" or error_message:
                stats["harness_error"] = error_message or "pi model request failed"
                stats["stop_reason"] = "harness_error"
                emit("❌", _clip(stats["harness_error"], args.max_chars))

            usage = msg.get("usage") or {}
            out = usage.get("output") or 0
            inp = usage.get("input") or 0
            cost = (usage.get("cost") or {}).get("total") or 0

            # Authoritative totals: sum per-message usage across all
            # assistant message_end events seen so far.
            stats["output_tokens"] = stats.get("output_tokens", 0) + out
            stats["input_tokens"] = stats.get("input_tokens", 0) + inp
            stats["cache_read_input_tokens"] = (
                stats.get("cache_read_input_tokens", 0) + (usage.get("cacheRead") or 0))
            stats["cache_creation_input_tokens"] = (
                stats.get("cache_creation_input_tokens", 0) + (usage.get("cacheWrite") or 0))
            stats["total_cost_usd"] = (stats.get("total_cost_usd") or 0) + cost
            stats["tokens_source"] = "pi_json"

            # True reasoning effort: pi reports thinking tokens separately in
            # usage.reasoning (part of output). Sum across messages.
            r = usage.get("reasoning")
            if isinstance(r, (int, float)):
                stats["reasoning_tokens"] = (stats.get("reasoning_tokens") or 0) + int(r)

            stats["output_tokens_live_estimate"] += out
            stats["assistant_messages"] += 1

            texts = [b.get("text", "") for b in msg.get("content") or []
                     if isinstance(b, dict) and b.get("type") == "text"]
            preview = " ".join(t for t in texts if t and t.strip())
            if preview:
                emit("💬", _clip(preview, args.max_chars))

    return stats["output_tokens_live_estimate"] >= args.max_output_tokens


def _parse_event_cline(evt, etype, stats, emit, args):
    """Parse one JSONL event from `cline --json`.

    Authoritative totals come from the final ``run_result`` event's
    ``aggregateUsage`` (falling back to its ``usage``, then to
    ``agent_event``/``done``'s ``usage``). ``agent_event``/``usage`` carries
    a cumulative running ``outputTokens`` count, used only as the live
    budget signal until ``run_result`` arrives. Display is non-spammy:
    ``content_start`` streams token-by-token, so we only preview text on
    ``content_end``/``done``, not on every delta.
    """
    def _apply_usage(usage, source):
        out = usage.get("outputTokens")
        if out is None:
            return
        stats["output_tokens"] = out
        stats["tokens_source"] = source
        stats["input_tokens"] = usage.get("inputTokens", 0)
        stats["cache_read_input_tokens"] = usage.get("cacheReadTokens", 0)
        stats["cache_creation_input_tokens"] = usage.get("cacheWriteTokens", 0)
        stats["total_cost_usd"] = usage.get("totalCost")
        stats["output_tokens_live_estimate"] = max(
            stats["output_tokens_live_estimate"], out)

    if etype == "run_result":
        usage = evt.get("aggregateUsage") or evt.get("usage") or {}
        _apply_usage(usage, "cline_json")
        text = evt.get("text")
        if text and str(text).strip():
            emit("💬", _clip(text, args.max_chars))
        return False

    if etype != "agent_event":
        return False

    ev = evt.get("event") or {}
    et = ev.get("type")
    ctype = str(ev.get("contentType") or "")

    if et == "usage":
        out = ev.get("outputTokens")
        if isinstance(out, (int, float)):
            stats["output_tokens_live_estimate"] = max(
                stats["output_tokens_live_estimate"], out)
        return stats["output_tokens_live_estimate"] >= args.max_output_tokens

    if et == "done":
        usage = ev.get("usage") or {}
        # run_result (parsed above, if it arrives) is preferred, but a killed
        # or otherwise result-less run should still get done's usage.
        if stats["tokens_source"] is None:
            _apply_usage(usage, "cline_json")
        text = ev.get("text")
        if text and str(text).strip():
            emit("💬", _clip(text, args.max_chars))
        return stats["output_tokens_live_estimate"] >= args.max_output_tokens

    if et == "content_end":
        if "tool" in ctype.lower():
            stats["tool_calls"] += 1
            emit("🔧", _clip(ev.get("accumulated") or ev.get("text") or ctype,
                              args.max_chars))
        elif ctype == "text":
            text = ev.get("text") or ev.get("accumulated") or ""
            if text.strip():
                emit("💬", _clip(text, args.max_chars))
        elif ctype == "reasoning" and args.show_thinking:
            text = ev.get("reasoning") or ""
            if text.strip():
                emit("🤔", "(thinking)", _clip(text, args.max_chars))
        return False

    if isinstance(et, str) and "tool" in et.lower():
        stats["tool_calls"] += 1
        emit("🔧", _clip(et, args.max_chars))
        return False

    return False


def parse_event(harness, evt, etype, stats, emit, args):
    """Update stats and print a display line for one JSONL event. Returns
    True once the live output-token estimate has hit the budget (the caller
    kills the agent and stops reading).
    """
    if harness == "claude-code":
        return _parse_event_claude_code(evt, etype, stats, emit, args)
    if harness == "codex":
        return _parse_event_codex(evt, etype, stats, emit, args)
    if harness == "pi":
        return _parse_event_pi(evt, etype, stats, emit, args)
    if harness == "cline":
        return _parse_event_cline(evt, etype, stats, emit, args)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--harness", default="claude-code", choices=HARNESSES,
                   help="which coding-agent CLI to drive")
    p.add_argument("--workdir", default="/workspace")
    p.add_argument("--model", default=None)
    p.add_argument("--provider", default=None,
                   help="upstream provider route; only codex reads this "
                        "(e.g. 'openrouter' to bypass direct-OpenAI auth via "
                        "OpenRouter's Responses API). Ignored by other harnesses.")
    p.add_argument("--effort", default=None,
                   choices=["low", "medium", "high", "xhigh", "max"],
                   help="reasoning effort level passed to `claude --effort`; "
                        "if omitted the model default is used (high for Sonnet 5 / 4.6); "
                        "not supported by codex, where it is ignored")
    p.add_argument("--max-output-tokens", type=int, default=1_000_000)
    p.add_argument("--max-seconds", type=int, default=1800)
    p.add_argument("--grace-seconds", type=int, default=30,
                   help="on a budget stop, wait this long after SIGINT for the "
                        "CLI to flush its final authoritative usage event "
                        "(claude-code's result, cline's run_result) before "
                        "hard-killing the process group")
    p.add_argument("--tool-stall-seconds", type=int, default=600,
                   help="kill a tool call that has been executing this long "
                        "without finishing, so the harness hands the model an "
                        "error and the run continues. 0 disables the guard. "
                        "Must stay well above the slowest legitimate tool call "
                        "(agents on this benchmark run their own timing loops, "
                        "which take minutes).")
    p.add_argument("--stream-silence-seconds", type=int, default=3600,
                   help="stop the run when NO event of any kind has arrived for "
                        "this long AND no tool call is in flight -- i.e. the "
                        "model stream itself is dead rather than a tool being "
                        "slow. Only applies when no tool is executing, because "
                        "a running tool is legitimately silent for its whole "
                        "duration (that case is --tool-stall-seconds). 0 "
                        "disables. KEEP THIS VERY HIGH: measured legitimate "
                        "silences on live v2 runs reached 1606 s, 889 s and "
                        "601 s with no tool running and full recovery after "
                        "(one kimi run went quiet for 26.8 min and then "
                        "delivered 48k tokens at once). A short value kills "
                        "healthy runs, which corrupts results; a long one only "
                        "wastes some wall clock, which does not.")
    p.add_argument("--max-tool-stalls", type=int, default=25,
                   help="stop the run after this many stalled tool calls have "
                        "been killed; a model stuck in a retry loop would "
                        "otherwise stall indefinitely under an unbudgeted run")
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
        "reasoning_effort": (
            args.effort if args.effort
            else "model-default (high)" if args.harness == "claude-code"
            else "provider-default"),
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
        # "True effort": reasoning/thinking tokens the model actually produced.
        # Availability is per-harness: pi reports it (usage.reasoning); codex
        # (OpenAI Responses) exposes it best-effort; claude-code folds thinking
        # into output_tokens (not separable); cline does not report it (use the
        # time-based reasoning_seconds proxy there). None until a value is seen.
        "reasoning_tokens": None,
        "assistant_messages": 0,
        "stop_reason": "completed",
        # Stall guard: tool calls killed for exceeding --tool-stall-seconds.
        # A non-zero count means this run was assisted and should be read as
        # such -- but assisted uniformly and automatically, unlike the ad-hoc
        # external watchdog it replaces, which ran for one model only.
        "tool_stalls": 0,
        "tool_stall_events": [],
        "budget_tool_stall_seconds": args.tool_stall_seconds,
        "budget_stream_silence_seconds": args.stream_silence_seconds,
    }
    start = time.monotonic()

    stderr_log = open(os.path.join(args.workdir, "agent_stderr.log"), "w")
    # stdin=DEVNULL, not inherited: `start_new_session=True` leaves the agent
    # with no controlling terminal, so an inherited-but-idle stdin (a pipe, a
    # closed tty) can leave the CLI blocked on a read with no events emitted at
    # all -- observed as a run that burns its entire wall clock and reports
    # zero tokens and zero tool calls. Nothing here ever feeds the agent stdin.
    proc = subprocess.Popen(cmd, cwd=args.workdir,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=stderr_log,
                            text=True, start_new_session=True)

    def _teardown_detached():
        # Some harnesses delegate work to a detached helper that escapes the
        # process group. cline hands the task to a background "hub daemon"
        # (`--cline-hub-daemon`) which killpg cannot reach and which keeps our
        # stdout pipe open — so stop it explicitly, or the run never ends.
        if args.harness != "cline":
            return
        dd = os.path.join(args.workdir, ".cline_data")
        try:
            subprocess.run(["cline", "hub", "stop"], timeout=15,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        for pat in ("cline-hub-daemon", dd):
            try:
                subprocess.run(["pkill", "-f", pat],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass

    # Two-phase shutdown on a budget stop: SIGINT first (graceful_stop) so a
    # harness that only reports authoritative totals in a single final event
    # (claude-code's `result`, cline's `run_result`) gets a chance to flush it
    # before we hard-kill — otherwise a budget stop always falls back to the
    # live token estimate / null cost. pi (per-message) and codex (per-turn)
    # already report incrementally and don't need this, but are unaffected by
    # it either way. `shutdown_state` is a plain dict (not nonlocal-able
    # scalars) so both phases can share idempotency flags and the pending
    # hard-kill timer handle across closures.
    shutdown_state = {"graceful_started": False, "hard_kill_started": False,
                       "hard_kill_timer": None}

    def hard_kill():
        if shutdown_state["hard_kill_started"]:
            return
        shutdown_state["hard_kill_started"] = True
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None  # launcher already exited (e.g. delegated to a daemon)
        if pgid is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pgid, sig)
                except OSError:
                    break
                exited = False
                for _ in range(50):  # up to ~5s for graceful exit before escalating
                    if proc.poll() is not None:
                        exited = True
                        break
                    time.sleep(0.1)
                if exited:
                    break
        # Kill detached helpers killpg can't reach (cline hub daemon), then
        # close stdout so the main read loop can't block on a pipe a detached
        # child is still holding open.
        _teardown_detached()
        try:
            proc.stdout.close()
        except Exception:
            pass

    def graceful_stop(reason):
        if shutdown_state["graceful_started"]:
            return
        shutdown_state["graceful_started"] = True
        if stats["stop_reason"] == "completed":
            stats["stop_reason"] = reason
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except Exception:
            pass  # best-effort; hard_kill still fires after the grace window
        # Do NOT touch proc.stdout here — the main loop must keep draining so
        # a final usage event emitted during the grace window is captured.
        hk_timer = threading.Timer(args.grace_seconds, hard_kill)
        hk_timer.daemon = True
        shutdown_state["hard_kill_timer"] = hk_timer
        hk_timer.start()

    timer = threading.Timer(args.max_seconds, graceful_stop,
                             args=("time_budget_exceeded",))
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

    # ---- stall guard -----------------------------------------------------
    # A tool call that never returns used to consume the entire wall clock and
    # report `time_budget_exceeded`, which is indistinguishable from "the model
    # was slow" -- that is what cost deepseek three of four runs, and what
    # forced an external, deepseek-only watchdog that made its surviving number
    # an assisted one. The fix is to kill the hung *child*, not the agent: the
    # harness sees its subprocess die, hands the model an error as the tool
    # result, and the run carries on. Applied to every run, so no model is
    # quietly given help another did not get.
    tool_state = {"started": None, "seq": 0}
    stream_state = {"last": time.monotonic()}
    stall_stop = threading.Event()

    def stall_watchdog():
        while not stall_stop.wait(5.0):
            started = tool_state["started"]
            if started is None:
                # No tool executing, so silence here means the model stream
                # itself has died -- the connection stays open and simply
                # stops delivering, with no error event to notice. Killing a
                # child cannot help (there is none), so end the run and let
                # sweep.sh retry it. Observed live: a kimi session sat at 6%
                # CPU with zero children and zero events for 25 minutes, and
                # would otherwise have burned the full 7200 s runaway guard.
                # This is very likely the v1 mstats-kendalltau run that lost
                # 407.8 s of 600 s to neither reasoning nor tools.
                quiet = time.monotonic() - stream_state["last"]
                if (args.stream_silence_seconds > 0
                        and quiet >= args.stream_silence_seconds
                        and not shutdown_state["graceful_started"]):
                    print(f"{stamp()} [runner] no events for {quiet:.0f}s with no "
                          f"tool running — model stream is dead, stopping",
                          flush=True)
                    stats["stream_stalled_seconds"] = round(quiet, 1)
                    graceful_stop("stream_stalled")
                    return
                continue
            elapsed = time.monotonic() - started
            if elapsed < args.tool_stall_seconds:
                continue
            victims = _descendants(proc.pid)
            print(f"{stamp()} [runner] tool call stalled {elapsed:.0f}s "
                  f"(> {args.tool_stall_seconds}s) — killing "
                  f"{len(victims)} descendant process(es)", flush=True)
            for pid in victims:
                for sig in (signal.SIGKILL,):
                    try:
                        os.kill(pid, sig)
                    except OSError:
                        pass
            stats["tool_stalls"] += 1
            stats["tool_stall_events"].append({
                "at_wall_seconds": round(time.monotonic() - start, 1),
                "stalled_seconds": round(elapsed, 1),
                "killed_pids": victims,
            })
            # Clear it here rather than waiting for the harness's end event:
            # if the kill does not actually unblock the tool, the next check
            # would otherwise fire every 5 s forever.
            tool_state["started"] = None
            if stats["tool_stalls"] >= args.max_tool_stalls:
                print(f"{stamp()} [runner] {stats['tool_stalls']} stalled tool "
                      f"calls — giving up on this run", flush=True)
                graceful_stop("tool_stall_limit")
                return

    watchdog = None
    if args.tool_stall_seconds > 0:
        watchdog = threading.Thread(target=stall_watchdog, daemon=True)
        watchdog.start()

    # Gap accounting: attribute the wall-time between events to model reasoning
    # vs tool execution. Most harnesses use our own read clock and attribute
    # each gap to the CURRENT event's phase (the work that produced it). cline
    # is special on two counts — it can batch-emit its JSONL (read-clock gaps
    # collapse to ~0), and it has no distinct tool-result event — so we use
    # cline's own per-event 'ts' and attribute each gap to the PREVIOUS event's
    # phase (the activity running DURING the gap, e.g. a tool executing after a
    # content_end/tool event, before the next content_start).
    last_event_time = time.monotonic()
    last_epoch = None
    prev_phase = None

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
            phase = event_phase(args.harness, etype, evt)

            stream_state["last"] = time.monotonic()
            boundary = tool_boundary(args.harness, etype, evt)
            if boundary == "start":
                tool_state["started"] = time.monotonic()
                tool_state["seq"] += 1
            elif boundary == "end":
                tool_state["started"] = None

            if args.harness == "cline":
                ep = _event_epoch("cline", evt)
                if ep is not None:
                    if last_epoch is not None and prev_phase is not None:
                        gap = ep - last_epoch
                        if gap > 0:
                            if prev_phase == "reasoning":
                                stats["reasoning_seconds"] += gap
                            elif prev_phase == "tool":
                                stats["tool_seconds"] += gap
                    last_epoch = ep
                if phase is not None:
                    prev_phase = phase
            else:
                now = time.monotonic()
                gap = now - last_event_time
                last_event_time = now
                if phase == "reasoning":
                    stats["reasoning_seconds"] += gap
                elif phase == "tool":
                    stats["tool_seconds"] += gap
            # Events that don't map to either phase still advance the clock
            # but the gap isn't attributed anywhere.

            if parse_event(args.harness, evt, etype, stats, emit, args):
                if not shutdown_state["graceful_started"]:
                    print(f"{stamp()} [runner] output-token budget exhausted "
                          f"({stats['output_tokens_live_estimate']}) — stopping agent",
                          flush=True)
                graceful_stop("token_budget_exceeded")
                # Keep draining: don't break. The loop ends naturally either on
                # EOF (process exits on its own after SIGINT, during the grace
                # window) or when hard_kill() closes stdout after grace-seconds
                # (raises ValueError below).

        proc.wait(timeout=60)
    except ValueError:
        # hard_kill() closed stdout from the timer thread to unblock this loop.
        try:
            proc.wait(timeout=10)
        except Exception:
            pass
    except subprocess.TimeoutExpired:
        if stats["stop_reason"] == "completed":
            stats["stop_reason"] = "hang_after_close"
        hard_kill()
    finally:
        timer.cancel()
        stall_stop.set()
        # If the process exited on its own during the grace window, cancel the
        # pending hard-kill timer so it doesn't fire (and kill nothing / log
        # spuriously) after this function has already moved on.
        hk_timer = shutdown_state.get("hard_kill_timer")
        if hk_timer is not None:
            hk_timer.cancel()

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

    # Defensive clamp: timestamp-based gap accounting (cline) can over-count if
    # the CLI's hub daemon pollutes the event stream; never report more active
    # time than wall time.
    wall = stats["wall_seconds"]
    active = stats["reasoning_seconds"] + stats["tool_seconds"]
    if wall > 0 and active > wall:
        scale = wall / active
        stats["reasoning_seconds"] *= scale
        stats["tool_seconds"] *= scale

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
          f"{stats.get('num_turns', '?')} turns"
          + (f" | {stats['tool_stalls']} stalled tool call(s) killed"
             if stats["tool_stalls"] else ""), flush=True)
    solution = os.path.join(args.workdir, "solution.py")
    print(f"[runner] solution.py {'present' if os.path.exists(solution) else 'MISSING'}",
          flush=True)
    # Exit non-zero on anything that makes this run unrepresentative of the
    # model, so sweep.sh retries it instead of scoring a truncated session.
    # Both of these are infrastructure faults: a provider error, or a stream
    # that stopped delivering. Neither says anything about the model.
    if stats.get("harness_error") or stats["stop_reason"] == "stream_stalled":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
