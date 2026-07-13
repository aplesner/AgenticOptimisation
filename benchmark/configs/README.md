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
| `HARNESS` | `claude-code` | which agent CLI to run: `claude-code`\|`codex`\|`zcode`\|`pi`\|`cline` |
| `MODEL` | Claude Code default | model id passed to the harness CLI |
| `PROVIDER` | (informational) | which API the model is billed/routed through: `anthropic`\|`openai`\|`openrouter`\|`zhipu` — not read by the harness, documents which auth env var is needed |
| `EFFORT` | model default (`high` for Sonnet 5 / 4.6) | reasoning effort passed to `claude --effort` (claude-code only): `low`\|`medium`\|`high`\|`xhigh`\|`max`; ignored by other harnesses |
| `MAX_TOKENS` | `1000000` | output-token budget; agent is killed when exceeded |
| `MAX_SECONDS` | `1800` | wall-clock budget in seconds |
| `SANDBOX` | `container` | where the agent runs: `container` (baked into the benchmark image) or `host` (CLI not yet in the image) |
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
| zhipu | `ZHIPUAI_API_KEY` |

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
| `gpt-5-6-terra.sh` | codex | gpt-5.6-terra | openai | supported |
| `gpt-5-6-luna.sh` | codex | gpt-5.6-luna | openai | supported |
| `gpt-5-6-sol.sh` | codex | gpt-5.6-sol | openai | supported |
| `glm-5-2.sh` | zcode | z-ai/glm-5.2 | zhipu | scaffold (zcode CLI not yet wired) |
| `qwen3-6-pi.sh` | pi | qwen/qwen3.6-35b-a3b | openrouter | scaffold (pi CLI not yet wired) |
| `qwen3-6-cline.sh` | cline | qwen/qwen3.6-35b-a3b | openrouter | scaffold (cline CLI not yet wired) |
| `nemotron-pi.sh` | pi | nvidia/nemotron-3-ultra-550b-a55b | openrouter | scaffold (pi CLI not yet wired) |
| `nemotron-cline.sh` | cline | nvidia/nemotron-3-ultra-550b-a55b | openrouter | scaffold (cline CLI not yet wired) |
| `gemma-pi.sh` | pi | google/gemma-4-31b-it | openrouter | scaffold (pi CLI not yet wired) |
| `gemma-cline.sh` | cline | google/gemma-4-31b-it | openrouter | scaffold (cline CLI not yet wired) |

"scaffold" means the config file is complete and correctly set up, but the
underlying CLI isn't installed / wired into `agent_runner.py` yet, so running
it will fail at the agent step until that support lands.
