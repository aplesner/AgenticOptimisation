# Run configs

Each `*.sh` here is a runnable config: it `export`s the knobs and then execs
the harness. Run one directly:

```sh
export ANTHROPIC_API_KEY=sk-ant-...        # or CLAUDE_CODE_OAUTH_TOKEN
./benchmark/configs/sonnet-5.sh            # auto-named run
./benchmark/configs/sonnet-5.sh my-name    # explicit run name
```

Or point the harness at a config without making it executable:

```sh
CONFIG=benchmark/configs/sonnet-4-6.sh ./benchmark/harness/run_agent.sh
```

## New default: agent-only locally, benchmark on the cluster

The pipeline no longer benchmarks locally. Every config here execs
**`run_agent.sh`**, which only runs the local agent phase (the model does its
work in the sandbox and produces a submission — no scoring happens on your
machine). The full flow is split in three steps:

1. `./benchmark/configs/<config>.sh [run-name]` — runs `harness/run_agent.sh`,
   producing `runs/<run-name>/` locally.
2. `harness/upload.sh <run-name>` — ships the run up to the cluster.
3. `run_verify` (on the cluster) — scores the uploaded run and produces
   `results/<run-name>.json`.

## Knobs (all optional, with defaults)

| variable | default | meaning |
|----------|---------|---------|
| `RUN_NAME` | (required) | leaderboard/run label; also `runs/<name>/` and `results/<name>.json` |
| `HARNESS` | `claude-code` | which agent CLI to run: `claude-code`\|`codex`\|`pi`\|`cline` |
| `MODEL` | Claude Code default | model id passed to the harness CLI |
| `PROVIDER` | (unset) | which API the model is billed/routed through: `anthropic`\|`openai`\|`openrouter`. For most harnesses this is informational (documents which auth env var is needed); for `codex` it is **consumed** by `agent_runner.py --provider` to pick routing: `openai` (default, or unset) does a normal `codex login`-based direct-OpenAI run, `openrouter` points codex at OpenRouter's Responses API (`wire_api=responses`) using `OPENROUTER_API_KEY` instead — this is how GPT configs run without a ChatGPT/codex login |
| `EFFORT` | model default (`high` for Sonnet 5 / 4.6) | reasoning effort passed to `claude --effort` (claude-code only): `low`\|`medium`\|`high`\|`xhigh`\|`max`; ignored by other harnesses |
| `MAX_TOKENS` | `1000000` | output-token budget; agent is killed when exceeded |
| `MAX_SECONDS` | `1800` | wall-clock budget in seconds |
| `GRACE_SECONDS` | `30` (agent_runner default) | graceful-shutdown window: on a budget stop the harness is first sent SIGINT and given this many seconds to flush its final usage event (so tokens+cost are still captured when the CLI supports it) before a hard kill |
| `SANDBOX` | `container` | where the agent runs: `container` (baked into the benchmark image) or `host` (CLI installed on the host instead, e.g. `pi`/`cline`) |
| `MEMORY` | `8g` | container memory limit (RAM = swap, so no swapping) |
| `CPUS` | `4` | container CPU limit |
| `ENGINE` | `podman` | container engine (`docker` also works) |
| `IMG` | `agentic-opt-bench` | image tag |

Auth is via env vars you set before running a config — never hardcode keys in
a config file:

| `PROVIDER` | env var |
|------------|---------|
| anthropic | `ANTHROPIC_API_KEY` (or `CLAUDE_CODE_OAUTH_TOKEN`) |
| openai | `OPENAI_API_KEY` |
| openrouter | `OPENROUTER_API_KEY` |

Note: `codex` (the GPT configs) now defaults to `PROVIDER=openrouter`, routed
through OpenRouter's Responses API — so it needs `OPENROUTER_API_KEY`, not
`OPENAI_API_KEY`. Native-OpenAI codex is still available: set
`PROVIDER=openai` (or leave it unset) and run `codex login` first.

Precedence: positional args to `run_agent.sh` > values a config file exports >
whatever is already in your environment > the defaults above.

To change a limit, edit the config's `export` lines (or override inline, e.g.
`MAX_TOKENS=250000 ./benchmark/configs/sonnet-5.sh`).

## Available configs

| config | harness | model | provider | status |
|--------|---------|-------|----------|--------|
| `sonnet-5.sh` | claude-code | claude-sonnet-5 | anthropic | supported |
| `sonnet-4-6.sh` | claude-code | claude-sonnet-4-6 | anthropic | supported |
| `haiku.sh` | claude-code | claude-haiku-4-5 | anthropic | supported |
| `gpt-5-6-terra.sh` | codex | openai/gpt-5.6-terra | openrouter | supported |
| `gpt-5-6-luna.sh` | codex | openai/gpt-5.6-luna | openrouter | supported |
| `gpt-5-6-sol.sh` | codex | openai/gpt-5.6-sol | openrouter | supported |
| `glm-5-2.sh` | pi | z-ai/glm-5.2 | openrouter | supported |
| `qwen3-6-pi.sh` | pi | qwen/qwen3.6-35b-a3b | openrouter | supported |
| `qwen3-6-cline.sh` | cline | qwen/qwen3.6-35b-a3b | openrouter | supported |
| `nemotron-pi.sh` | pi | nvidia/nemotron-3-ultra-550b-a55b | openrouter | supported |
| `nemotron-cline.sh` | cline | nvidia/nemotron-3-ultra-550b-a55b | openrouter | supported |
| `gemma-pi.sh` | pi | google/gemma-4-31b-it | openrouter | supported |
| `gemma-cline.sh` | cline | google/gemma-4-31b-it | openrouter | supported |
| `laguna-s-2-1-pi.sh` | pi | poolside/laguna-s-2.1 | openrouter | supported; multinomial-cov pilot |
| `kimi-k3-pi.sh` | pi | moonshotai/kimi-k3 | openrouter | supported; **43.16x on rvs — best like-for-like** |
| `deepseek-v4-flash-0731-pi.sh` | pi | deepseek/deepseek-v4-flash-0731 | openrouter | supported, but no valid rvs score in 2 attempts (see NOTES.md) |
| `gpt-5-6-luna-openai.sh` | pi | gpt-5.6-luna | **openai** | supported; native-OpenAI route, designated driver for new tasks |

Two notes on the newest configs:

- `deepseek-v4-flash-0731-pi.sh` uses a model id that is **not in pi's catalog**,
  so pi prints `Warning: Model "..." not found for provider "openrouter". Using
  custom model id.` This is benign — the id is passed through to OpenRouter and
  routes correctly.
- `gpt-5-6-luna-openai.sh` is the only config using `PROVIDER=openai`. `pi`
  consumes it as `pi --provider openai` and reads `OPENAI_API_KEY`. Its sibling
  `gpt-5-6-luna-pi.sh` is the same model via OpenRouter, kept so the two routes
  can be A/B'd.

`pi` and `cline` run with `SANDBOX=host`: both CLIs are installed on the host
(via Homebrew) rather than baked into the benchmark image, so their configs
run the agent phase directly on the host machine instead of in a container.
