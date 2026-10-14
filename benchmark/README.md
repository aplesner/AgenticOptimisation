# Agentic optimisation benchmark: von Mises–Fisher sampling

A small agentic benchmark: the agent is dropped into a container with the full
`scipy/stats/_multivariate.py` source and asked to make
`vonmises_fisher_gen.rvs()` (line ~7516) **as fast as possible for dimensions
up to 2048**, producing a self-contained `solution.py`. A separate verifier
then checks statistical equivalence against the pinned original and measures
speed and peak memory. Because the function is stochastic, correctness is
judged on the *distribution* of samples: two-sample Kolmogorov–Smirnov tests
on the empirical CDFs of 1-D projections (onto `mu` and onto random
directions) across a grid of `(dim, kappa)`.

The original publication dataset remains RVS-only. A reviewed inventory for extending
the benchmark to other methods in the pinned SciPy source is available in
[`candidates/`](candidates/): 73 non-vMF public methods were screened, yielding
27 Tier A and 21 Tier B candidates. The first generalized pilot,
`multinomial-cov`, is runnable; the remaining entries are planning targets.

## Layout

```
original/multivariate.py     pinned reference (full scipy file, given to the agent)
benchmark/
  task/<task>/PROMPT.md      task-specific agent contracts
  candidates/                reviewed future-task inventory from pinned SciPy sources
  Dockerfile                 python3.12 + numpy + scipy + torch + Claude Code + Codex
  harness/run_agent.sh       LOCAL default: build image (if SANDBOX=container) + run the
                             agent phase only — no verify. Produces the run bundle.
  harness/run_local.sh       run several configs' agent phases in parallel, locally
                             (cap via PARALLEL, default 3)
  harness/upload.sh          rsync a run bundle (or several) up to the cluster
  harness/run_verify.sh      runs ON THE CLUSTER: offline (--network=none) verify of a
                             shipped run bundle + copy result + rebuild leaderboard
  harness/run.sh             back-compat all-in-one convenience: run_agent.sh then
                             run_verify.sh on one machine
  cluster/                   tik42x rsync + Apptainer + sequential Slurm-array workflow
  harness/agent_runner.py    drives the selected harness (claude-code, codex, ...) and
                             enforces the token/wall-clock budgets
  verifier/verify.py         interface + KS equivalence + timing + memory
  verifier/memprobe.py       subprocess peak-RSS probe
  verifier/refload.py        loads the pinned file / the solution in isolation
  verifier/reference_numpy.py numpy Householder sampler (size calibration only)
  harness/sweep.sh           run one config over many tasks, N at a time, with retries
  harness/launch_v2.sh       the v2 pack: 35 wide tasks x 3 models, unbudgeted
  harness/smoke_test.sh      asserts a run bundle is well-formed; run before a pack
  leaderboard.py             renders results/*.json → LEADERBOARD.html
                             (--suite rvs|rvs-family|wide35|all|t1,t2,... picks
                             the scored task set; unsolved tasks count as 1.00x)
  runs/<name>/               per-run workspace + logs + run_meta.json (gitignored)
  results/<name>.json        one result per run (committed)
```

## Running

The pipeline is **split** so that the agent phase (cheap, run anywhere) is
decoupled from the verify/benchmark phase (needs consistent hardware — it
measures wall-clock timing and peak memory, so it should run on a dedicated
cluster machine rather than a laptop that might thermal-throttle or have
background load). By default nothing is benchmarked locally:

1. **`run_agent.sh`** (local) — builds the image (if `SANDBOX=container`) and
   runs the agent phase only, producing `runs/<name>/workspace/solution.py`,
   `agent_stats.json`, `agent.log`, and `run_meta.json`. No verify.
2. **`upload.sh`** (local → cluster) — rsyncs the run bundle to the cluster.
3. **`run_verify.sh`** (on the cluster) — runs the offline (`--network=none`)
   verifier against the shipped bundle, copies the result, and rebuilds the
   leaderboard.

`run_local.sh` runs several configs' agent phases in parallel locally (capped
by `PARALLEL`, default 3), so you can queue up a batch before shipping them.
For the configured ETH cluster, `benchmark/cluster/submit.sh --all` synchronizes
minimal run bundles to `net_scratch` and submits a sequential array on one
fixed arton CPU node; see [cluster/README.md](cluster/README.md). `run.sh`
remains as a back-compat, all-in-one convenience that runs `run_agent.sh` then
`run_verify.sh` on a single machine (handy for local smoke tests where
cluster-grade timing isn't the point).

Requirements: podman (or docker: `ENGINE=docker`) and a credential for
whichever harness/provider you're using (see the matrix below).

```sh
# one-time podman VM setup (give it more than the container limit)
podman machine set --memory 10240 --cpus 6
podman machine start

export ANTHROPIC_API_KEY=sk-ant-...        # or CLAUDE_CODE_OAUTH_TOKEN=$(claude setup-token)

# default split flow
./benchmark/harness/run_agent.sh my-first-run           # local: agent phase only
./benchmark/harness/upload.sh my-first-run              # ship the bundle to the cluster
ssh cluster ./benchmark/harness/run_verify.sh my-first-run   # on the cluster: verify + leaderboard

# one-machine convenience (no cluster involved)
./benchmark/harness/run.sh my-first-run opus
```

Budgets and limits (defaults: 1M output tokens, 1800 s, 8 GB RAM, 4 CPUs) are
overridable via env vars. Reasoning effort is set explicitly with `EFFORT`
(`low`|`medium`|`high`|`xhigh`|`max`, passed to `claude --effort`, claude-code
only); if unset the model default is used (`high` for Sonnet 5 / 4.6):

```sh
MAX_TOKENS=200000 MAX_SECONDS=600 EFFORT=high MEMORY=4g ./benchmark/harness/run_agent.sh smoke haiku
```

### Harnesses and models

A **harness** (coding-agent CLI, selected via `HARNESS` / `--harness`) drives
a **model** — they're independent knobs. Supported harnesses today:

| harness | provider | example models | auth | status |
|---------|----------|-----------------|------|--------|
| `claude-code` (default) | anthropic | claude-sonnet-5, claude-sonnet-4-6, claude-haiku-4-5 | `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` | fully supported |
| `codex` | openrouter | openai/gpt-5.6-terra, openai/gpt-5.6-luna, openai/gpt-5.6-sol | `OPENROUTER_API_KEY` | fully supported |
| `pi` | openrouter | qwen/qwen3.6-35b-a3b, nvidia/nemotron-3-ultra-550b-a55b, google/gemma-4-31b-it, z-ai/glm-5.2, moonshotai/kimi-k3, deepseek/deepseek-v4-flash-0731 | `OPENROUTER_API_KEY` | fully supported |
| `pi` | openai | gpt-5.6-luna | `OPENAI_API_KEY` | fully supported |
| `cline` | openrouter | qwen/qwen3.6-35b-a3b, nvidia/nemotron-3-ultra-550b-a55b, google/gemma-4-31b-it | `OPENROUTER_API_KEY` | fully supported |

`claude-code` and `codex` are baked into the benchmark image; `pi` and
`cline` run with `SANDBOX=host` (agent runs directly on the host, outside the
container) since both CLIs are installed on the host machine (via Homebrew)
and not yet baked into the image.

`codex` can target OpenRouter instead of OpenAI directly: setting
`PROVIDER=openrouter` (consumed by `agent_runner.py --provider`, not just
informational) points codex at OpenRouter's Responses API
(`wire_api=responses`) and authenticates with `OPENROUTER_API_KEY` — this is
how the GPT configs above run without a ChatGPT/codex login. Native-OpenAI
codex is still available: set `PROVIDER=openai` (or leave it unset) and run
`codex login` first.

`agent_runner.py` also takes `--grace-seconds` (config knob `GRACE_SECONDS`,
default 30): on a budget stop the harness is first sent SIGINT and given this
window to flush its final usage event before a hard kill, so tokens and cost
are still captured when the CLI supports a graceful shutdown.

`--tool-stall-seconds` (knob `TOOL_STALL_SECONDS`, default 600) is the stall
guard: a single tool call still executing after this long has its child
processes killed, so the harness returns an error to the model and the run
continues instead of one hung command draining the whole clock. `pi` has no
per-tool-call timeout of its own, and without this a hang is indistinguishable
from a slow model — it reports `time_budget_exceeded` either way. Keep the
threshold well above the slowest legitimate tool call: agents here run their
own timing loops, which take minutes. `--max-tool-stalls` (default 25) stops a
run that is stalling repeatedly. Kills are recorded in `agent_stats.json` as
`tool_stalls` / `tool_stall_events`; a non-zero count means the run was
assisted, uniformly and automatically, and should be read as such.

The agent phase is allowed to fail without destroying the run bundle:
`run_agent.sh` always writes `run_meta.json` (with `agent_exit_status`) even
when the agent exits non-zero, then propagates that status so `sweep.sh` can
retry. A transient provider error mid-session — an upstream 520, say — used to
abort the script before that write, leaving a run with a good `solution.py`
that no verifier could be chosen for.

### Config files

Rather than remembering env vars, use a config file — a small shell script that
`export`s the knobs (`HARNESS`, `MODEL`, `PROVIDER`, ...) and execs
`run_agent.sh`. Ready-made ones live in `benchmark/configs/` (see
[configs/README.md](configs/README.md) for the full knob reference and the
complete config list, including the OpenAI and OpenRouter configs):

```sh
./benchmark/configs/sonnet-5.sh                 # Sonnet 5,   100k tokens, 600 s
./benchmark/configs/sonnet-4-6.sh               # Sonnet 4.6, 100k tokens, 600 s
./benchmark/configs/sonnet-5.sh my-run-name     # override the run name
```

Each config sets `HARNESS`, `MODEL`, `MAX_TOKENS`, `MAX_SECONDS` (edit those
`export` lines to change limits) and then execs `run_agent.sh`. You can also
point the harness at any config without running it directly:

```sh
CONFIG=benchmark/configs/sonnet-5.sh ./benchmark/harness/run_agent.sh
```

Once verified (locally via `run_verify.sh`/`run.sh`, or on the cluster), the
result lands at `benchmark/results/<name>.json` and regenerates
`benchmark/LEADERBOARD.html` (a self-contained page — open it in a browser;
click a row for per-case interface/KS/timing detail). Alongside the geomean
score, each row surfaces the harness, agent cost (`total_cost_usd`, where
available) and output tokens, the reasoning-vs-tool wall-time split
(reasoning fraction), and — in the per-case detail — mean ± std per-call
timings and throughput (Msamples/s) plus peak-RSS memory.

## How it works

**Agent phase.** The workspace (mounted at `/workspace`) contains `PROMPT.md`
and `multivariate.py`. `agent_runner.py` launches the selected `--harness`
headless and enforces the same token/wall-clock budgets and kill logic
regardless of which one is running: `claude-code` via
`claude -p --output-format stream-json`, `codex` via `codex exec --json`.
Adding a harness means adding one branch each to command-building and
event-parsing; the budget/kill/stats-recording logic (including the
`harness` field recorded in the stats) is shared and identical across all of
them. The runner tracks output tokens from the stream to enforce the budget
and SIGTERMs the process group when the token or wall-clock budget is hit —
whatever `solution.py` holds at that moment is what gets scored.

For `claude-code`, authoritative token usage and cost come from its final
`result` event (`result.usage` and `total_cost_usd`) rather than the
unreliable mid-stream counts. For `codex`, token/cost accounting is
best-effort only (parsed defensively from JSONL whose schema varies by
version, and `total_cost_usd` may be absent) — the **wall-clock budget is the
authoritative kill** for every harness, so a flaky token count never lets a
run overrun. The harness also records a reasoning-vs-tool **wall-time**
breakdown (`reasoning_seconds` / `tool_seconds` / `reasoning_fraction`) as a
proxy for reasoning effort; where available, `total_cost_usd` and output
tokens are the cost-grounded ground truth. The container is capped
(`--memory`, `--cpus`, `--pids-limit`) so a runaway agent can't take down the
host.

**Verify phase.** A *fresh* container with `--network=none` and the workspace
mounted read-only runs `verify.py`:

1. *Interface* — shapes for `size=None/int/tuple`, float64, unit norms,
   determinism given a seed (int and `Generator`), stream advancement on a
   shared `Generator`, `ValueError` on non-unit `mu` / `kappa <= 0`.
2. *Distribution* — dims {2,3,4,8,32,128,256,512,1024,2048} × kappa {1,50,1000}
   plus a rotation-sign edge case. 30k samples per implementation per case up to
   dim 512, then 8k for dims 1024/2048 (the original rotates in O(n·dim²), so a
   fixed 30k draw would cost ~57 s/call at dim 2048; the two-sample KS on 1-D
   projections still has ample power at 8k). Two-sample KS on 3 projections each,
   p-threshold 1e-4 with one fresh-seed/double-n retry so a single unlucky draw
   can't fail a run. `solution.py` is imported from an empty temp dir, so it
   can't smuggle in sibling files or pip installs from the agent phase.
3. *Performance* — **dual-reference adaptive timing** over dims
   {2,3,8,16,32,64,128,256,512,1024,2048} at a single representative `kappa=100`. Two
   reference implementations calibrate the measurement size (neither is scored):
   **scipy** (the pinned original) and **numpy** (`verifier/reference_numpy.py`,
   a numpy Householder sampler that is faster than scipy). For each dim the
   verifier finds two sizes — `scipy_size` and the larger `numpy_size` — so that
   one call of the respective reference takes ~5 s, each clamped so a call's
   output stays ≲1.2 GB (memory safety); when the cap binds, a call is repeated
   enough times to fill the window. The candidate is **probed once at
   `scipy_size`**: if that call is much faster than scipy (< ~1 s) it is timed at
   the larger `numpy_size` (so a fast solution is measured on enough samples to
   reach steady state), otherwise at `scipy_size` (the probe counts as the first
   repeat). Because the candidate and the original can be measured at different
   sizes, the comparable metric is **throughput** (Msamples/s), which is
   size-independent in steady state. Each measurement is repeated 3× (mean ±
   std). Score = geometric mean of per-case **throughput speedups**
   (`sol throughput / orig throughput`), valid only if phases 1–2 pass.
4. *Memory* — peak-RSS growth per case, plus a headline `dim=256` large call,
   measured for solution and original in separate subprocesses. The per-case
   probe size is capped (≲120 MB output) so the slow original probe stays quick
   at high dim; the memory *difference* between implementations is working set
   (e.g. scipy's O(dim²) rotation matrix), visible at any n. Baseline
   (process-floor) RSS is reported too.

Baseline numbers (Apple M-series, in-container numbers will differ): at
dim=256 the original samples at roughly a few hundredths of a Msample/s (its
O(n·d²) QR rotation dominates) and peaks well above its process floor for a
multi-hundred-MB output — there is real headroom in both dimensions.

## Sanity checks

Reference solutions in `benchmark/examples/` validate the verifier and seed the
leaderboard (current measured scores are in `LEADERBOARD.html`):

- `sol_scipy_wrapper.py` — delegates to installed scipy: passes, ~1x (a
  correctness/parity control).
- `sol_wrong_gaussian.py` — fast normalized-Gaussian impostor: every KS case
  fails at p≈0 → score invalid (verifies that fast-but-wrong scores nothing).
- `sol_householder.py` — numpy: same Wood rejection sampler but rotates with an
  O(n·d) Householder reflection instead of the O(n·d²) QR einsum. Big win at
  high dim, but *slower* than scipy's special-cased paths at dims 2–3, so a
  real solution still has to handle dispatch.
- `sol_torch_hh.py` — strong baseline: the torch (CPU) Householder sampler
  (adapted from `../vMF-sampling/src/vmf_torch_hh.py`), with the rejection loop,
  tangential direction, and in-place reflection all vectorised in torch
  float64. Honours numpy's `random_state` by seeding torch's RNG from it.

To re-run a smoke test locally without containers:

```sh
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python numpy scipy torch
.venv/bin/python benchmark/verifier/verify.py --quick \
  --solution path/to/solution.py \
  --original original/multivariate.py --out /tmp/result.json
```
