# v2 plan

Written 2026-08-10. The evidence behind every item is in
`benchmark/NOTES-V2.md`; this file is the ordered plan only.

**Status 2026-08-10: Phases 0, 1, 2 and 4 are implemented and the pack is
running. Phase 3 shipped its unbudgeted half; its Daytona half is deferred.
See "Implementation status" at the bottom for exactly what landed, what did
not, and two failure modes found during implementation that this plan had
not accounted for.**

**Goal of v2:** a benchmark where a model's number reflects how well it
optimizes code, not how fast it emits tokens, how it paces itself against a
budget it was told the wrong value for, or how many tasks it quietly skipped.

**Not in scope:** changing the verifier's timing methodology (dual-reference
adaptive throughput stays), or moving scoring off arton10.

---

## Phase 0 — Scoring correctness (do first; independent of everything else)

This is the newest finding and the cheapest fix, and it changes how every
existing result is read. It does not require re-running any agent.

**0.1 Make coverage part of the score.** Today `leaderboard.py` computes the
combined geomean over only the tasks a model got right, and `submit.sh` refuses
to submit a run with no `solution.py` at all — so an unsolved task leaves no
trace. Net effect: quitting is free, and the model that quits most often ranks
highest (kimi 20.69 on its own 20 tasks vs luna 9.54 on 33; on the 8 tasks both
solved, luna wins 28.65 to 17.81).

Decision: **score the full suite for every model, with unsolved or incorrect
tasks entering the geomean at 1.0x.** Rationale: 1.0x is literally what the
model delivered — no improvement over the reference. Not 0.0x, which makes the
geomean degenerate (`log 0`). This also treats GLM's "correct but not faster"
1.00x rows consistently, since they are the same outcome reached by a different
route.

**0.2 Always report `n_solved / n_total` next to the geomean**, and never
present a per-model-subset geomean without it. Add a coverage column to
`LEADERBOARD.html`.

**0.3 Emit a result row for a missing solution** instead of refusing to submit.
`submit.sh` should record `correct: false, reason: "no solution produced"` so
the task appears as an explicit FAIL rather than a gap. Keep the hard error for
*missing metadata* (that one is a bug, not a result).

**0.4 Rank on the full suite.** With 0.1-0.3 in place, a common-set restriction
is no longer needed to make models comparable.

**0.5 Tighten anticheat.** `suspicious_substrings` currently fires on docstring
text — both `norminvgauss-ppf` hits were false positives. Strip comments and
docstrings before scanning so real hits stay visible.

*Deliverable: rebuilt `LEADERBOARD.html` with coverage, from the cluster
results (not the stale host ones). No leaderboard is published before this.*

---

## Phase 1 — Harness safety (blocks Phase 3)

**1.1 Per-tool-call timeout.** `pi` has none, so one hung child drains the
entire wall clock and reports `time_budget_exceeded` — indistinguishable from
"the model was slow". This is what cost deepseek three of four runs and what
forced the external watchdog that makes its 3.626x an *assisted* number.
Timeout fires → kill that child, return an error to the model as a tool result,
let it recover. Applied uniformly, so no run needs babysitting.

**1.2 Retire the external watchdog** once 1.1 lands, and re-run deepseek
unassisted so its row stops carrying an asterisk.

**1.3 Keep the stray reaper, with its `|| true`.** It is load-bearing (three
orphans at 100% CPU for 15-30 h) and its failure mode was severe (aborted
`run_agent.sh` before the `run_meta.json` write, which silently routed 33 runs
to the wrong verifier). Add a harness smoke test that asserts `run_meta.json`
exists and names the expected task after a trivial run.

---

## Phase 2 — Prompt changes (the comparability break)

Everything here invalidates existing rows, so it happens in one shot, after
Phase 0/1, and is followed by a full re-run.

**2.1 Strip the stale budget bullet** from `rvs`, `entropy`, `fit`, `logpdf`,
`pdf`. They promise 1,000,000 output tokens and 1800 s; the `*-pi` tier
actually enforced 100,000 and 600 s. Replace with the harness-agnostic wording
the 36 newer tasks already use.

**2.2 State no budget at all.** No numbers, no "write a baseline early" pacing
advice — that advice is only correct under a tight clock and biases the model
toward shipping something trivial.

**2.3 Re-verify that no other prompt text encodes v1 assumptions** (container
memory, python version, available imports) that will not hold on Daytona.

---

## Phase 3 — Unbudgeted agent phase on Daytona

**3.1 Daytona snapshot** — python 3.12 + numpy/scipy/torch pinned to match the
verify image (`benchmark/Dockerfile`), `pi` CLI and workspace layout baked in,
zero-egress (`networkBlockAll`).

**3.2 `SANDBOX=daytona` backend** in `run_agent.sh` / `agent_runner.py`,
alongside `host` and `container`. Must emit `agent_stats.json` in the same
shape and pull `solution.py` back out. This also ends `SANDBOX=host` for
routine runs — agent runs currently execute on the laptop with permission and
sandbox checks disabled.

**3.3 Replace the wall clock with a runaway guard.** No wall-clock budget the
model plans against. Cost control becomes a token ceiling set high enough not
to bind (deepseek's uncapped run: 46 k tokens, $0.48) plus an outer kill in
hours that is a guard, not a budget. Requires 1.1 to be safe.

**3.4 Tier 2+ account** if agent runs go parallel — Tier 1's 10 vCPU pool
allows ~2 concurrent 4-vCPU sandboxes. Keys stay env-injected, never in config
files; confirm Daytona's injection does not persist them into the snapshot.

**3.5 Scoring is unchanged** — arton10, sequential, `--exclusive`, default
`BENCH_SIZE_CAP_BYTES`. Daytona is disqualified for timing (allocated vCPU on
shared hosts, no pinning, no published CPU model).

---

## Phase 4 — Re-run and publish

**4.1 Full re-run** of the pack on v2 across all 35+ tasks.

**4.2 v1 and v2 are separate tables.** Different prompts and different budget
regimes; do not merge them. Same discipline as the
`BENCH_SIZE_CAP_BYTES` and host-vs-arton10 splits.

**4.3 Report per-model:** full-suite geomean, coverage, and the stop-reason mix
(`completed` / `time_budget_exceeded` / `harness_error`). The stop-reason mix
is what makes a kimi-style reasoning-bound profile visible instead of hidden.

---

## Open questions

- **Does "unbudgeted" mean the model's own stop, or stop-when-not-improving?**
  Current evidence favours the model's own stop: deepseek ended at 3377 s of a
  7200 s allowance having used 46 k of 400 k tokens.
- **Do unsolved tasks enter at 1.0x, or do we publish quality and coverage as
  two separate numbers?** Phase 0 assumes 1.0x; worth a second look once the
  coverage column exists and the distortion is visible.
- **`mstats-kendalltau` lost 407.8 s of 600 s to neither reasoning nor tools**,
  and `factorial` / `norminvgauss-ppf` ended `harness_error`. Unexplained; may
  be a fourth failure mode that 1.1 does not cover.
- **arton11** is hardware-identical to arton10 but `DOWN+DRAIN`. Getting ISG to
  fix it doubles the exclusive-node pool at zero comparability cost — the
  highest-leverage capacity fix available.

---

## Implementation status (2026-08-10)

### Landed

**Phase 0 — scoring.** `leaderboard.py` now scores the *whole suite*, with an
unsolved or incorrect task entering the geomean at 1.00x (`task_score`), and
reports `n_solved/n_total` in a coverage column next to every score. The suite
is now an explicit `--suite` argument (`rvs` / `rvs-family` / `wide35` / `all`
/ an explicit list) rather than being inferred from whatever happens to be in
the results directory — inference silently redefines the denominator every
time a result is added. `submit.sh` records a run with no `solution.py` as an
explicit FAIL result instead of `exit 2`, and `--all` now enumerates by
`run_meta.json` so unsolved runs are visible to it at all; `sync.sh` matches.
`common.code_only()` strips comments and docstrings before the advisory
substring scan, which clears both `norminvgauss-ppf` false positives (verified
against the stored solutions) while leaving the AST-based `check_no_delegation`
untouched.

Effect on the v1 wide35 table, rebuilt from cluster results:

| model | v1 scoring (solved tasks only) | v2 scoring (full suite) | coverage |
| --- | --- | --- | --- |
| gpt-5.6-luna | 9.54x | **8.39x** | 33/35 |
| kimi-k3 | 20.69x *(ranked 1st)* | **5.65x** | 20/35 |
| glm-5.2 | 9.66x | **2.18x** | 12/35 |

The ranking inversion is the whole point: kimi's 20.69x was an average over
the 20 tasks it chose to attempt. On the 8 tasks it and luna both solved, luna
already won 28.65x to 17.81x.

**Phase 1 — stall guard.** Implemented in `agent_runner.py` rather than in
`pi` (which has no per-tool-call timeout and no flag to add one). `pi` brackets
every tool call with `tool_execution_start`/`tool_execution_end`, so the guard
times from the start event; a watchdog thread kills the hung *descendants* of
the agent process, leaving the agent itself alive to receive the error as a
tool result. Verified end to end against a real `sleep 3000`: killed at 28 s,
the model was told the command was interrupted, recovered, and the run ended
`completed` at 41 s instead of consuming the whole clock.

Measurement that shaped the design: a legitimate 90 s tool call emits one
`tool_execution_update` at t+0 and then *nothing* until it finishes, so silence
alone proves nothing and the threshold must sit above the slowest real tool
call. Default 600 s.

The external deepseek-only watchdog is retired (it lived in a scratchpad, so
there was nothing in the repo to delete). `benchmark/harness/smoke_test.sh` is
new and asserts the bundle invariants; it caught a real bug on its first run.

**Phase 2 — prompts.** All 41 prompts now state *no* budget. The five
rvs-family prompts' stale "1,000,000 output tokens and 1800 seconds" bullet is
gone, the harness-agnostic "budget is controlled by the harness" sentence is
gone from the other 36, and the "write a correct baseline early … before
optimizing" pacing advice is gone from all 34 that carried it — with each
task's specific *testing* instructions preserved, since those were substance,
not pacing. Under 2.3, all 36 wide prompts gained an explicit statement of the
scoring environment (Linux, python 3.12, numpy 2.4.1, scipy 1.18.0, 4 cores),
which they had never carried and which now matters more: the agent phase runs
on macOS/python 3.14 while scoring runs on arton10/python 3.12.

**Phase 3 — unbudgeted (partial).** `MAX_SECONDS=7200` / `MAX_TOKENS=400000`
are runaway guards, not budgets: no prompt mentions them, and a run that hits
one is a bug to investigate rather than a result. New configs
`*-v2.sh` for luna, kimi-k3 and deepseek.

**Phase 4 — launched.** 35 tasks x 3 models, model-sequential (complete rows
survive an interruption), concurrency 2.

### Not landed: Daytona (3.1, 3.2, 3.4)

`DAYTONA_API_KEY` is present and the API authenticates; `pi` is an npm package
(`@mariozechner/pi`), so a Linux snapshot is buildable. It was deferred rather
than built, and the agent phase still runs `SANDBOX=host`.

Reasoning: Daytona changes *where the agent works*, not what is measured —
scoring stays on arton10 either way (3.5), so no published number depends on
it. Tier 1's ~2 concurrent 4-vCPU sandboxes also match the concurrency the
laptop already runs at, so it buys no throughput. Against that, it needs a
snapshot, a new sandbox backend in `agent_runner.py`, and a remote-capable
rewrite of the stall guard (which currently kills local descendants by pid).
Blocking a multi-day pack on that was the wrong order. The isolation argument
for it — host runs execute with permission checks disabled — still stands and
is unaddressed.

### Two failure modes this plan did not anticipate

**1. A transient upstream error destroyed the run bundle.** The smoke test's
first run hit `OpenAI API error (520): 520 status code (no body)` mid-session.
`agent_runner.py` exits 2 on a harness error, and under `set -euo pipefail`
that aborted `run_agent.sh` *before* the `run_meta.json` write — producing a
run with a perfectly good `solution.py` and no metadata, which `submit.sh`
cannot route to a verifier. This is the same class of failure as the stray
reaper's `lsof` bug, and it answers the plan's open question about the
`factorial` / `norminvgauss-ppf` `harness_error` runs: that is the fourth
failure mode.

Fixed three ways: `run_agent.sh` captures the agent status, always writes the
bundle, records `agent_exit_status` in `run_meta.json`, and propagates the
status at the end; `sweep.sh` retries a failed agent phase up to 3 times,
preserving each failed attempt as `<run>.attempt<N>`; and the smoke test
asserts the bundle survives. Retries matter more under v2 than v1 — over ~100
long unbudgeted runs, transient provider errors are a certainty, and scoring
one as "the model did not solve this task" would be false.

**2. Config files silently beat explicit overrides.** `SMOKE_MAX_SECONDS=120`
was ignored because the v2 config pinned `MAX_SECONDS=7200` with a bare
assignment and `run_agent.sh` sources the config *after* the environment — the
smoke test launched with a 2-hour clock. Same trap as the `TASK` bug that once
turned a 35-task sweep into 35 runs of `rvs`. Every knob in the v2 configs is
now `${VAR:-default}`.

### Live risk during the v2 pack: OpenAI 520s

Within the first ten minutes of the pack, `boxcox-normmax` failed twice on
`OpenAI API error (520)` at 192 s and 282 s, each time preceded by several
`OpenAI Responses stream ended before a terminal response event` drops. A
concurrent run on the same route and a *larger* pinned source
(`betabinom-ppf`, 216 KB vs 189 KB) was unaffected, so it is neither
task-specific nor context-size-driven.

**Resolved by switching luna to OpenRouter — see the diagnosis below, which
overturns the first conclusion recorded here.** The reasoning that follows was
based on aggregate history and was wrong for this specific fault; it is kept
because the historical rates still matter when deciding whether to switch back.

| provider | runs | `harness_error` | rate |
| --- | --- | --- | --- |
| openai | 37 | 0 | 0.0% |
| openrouter | 103 | 4 | 3.9% |
| anthropic | 10 | 0 | 0.0% |

Native OpenAI was flawless across 37 v1 runs; OpenRouter is the flakier route.
So this is a transient upstream incident, not a bad route choice, and moving
luna to OpenRouter would raise the failure rate and break internal consistency
across the 35 luna runs.

**Root cause: OpenAI streaming + reasoning effort >= medium.** Isolated by
probing one variable at a time against a realistic 120 KB context:

| route | reasoning effort | streams completed |
| --- | --- | --- |
| OpenAI `/v1/responses` | none | 3/3 |
| OpenAI `/v1/responses` | low | 2/2 |
| OpenAI `/v1/responses` | **medium** | **0/2** |
| OpenAI `/v1/responses` | **high** | **0/4** |
| OpenRouter | high | 4/4 |

Every luna config runs `EFFORT=high`, so every luna session died within 2-3
minutes. **v2 luna therefore runs on OpenRouter** (`openai/gpt-5.6-luna`, new
config `gpt-5-6-luna-openrouter-v2.sh`, run prefix
`gpt-5-6-luna-openrouter-v2`). The alternative — dropping to `low`, the only
effort that survives the native route — would have changed what the benchmark
measures, which is far worse than changing the transport. The run prefix and
the `openai/` model-id prefix both record the route, so it cannot be silently
confused with v1's native-OpenAI luna rows.

**Re-test before assuming the native route is still broken.** Across all v1
runs it was 0 errors in 37; this is a live fault, not a property of the route.

**A methodological warning, recorded because it cost a wasted relaunch.** The
first recovery probe used a trivial "count to 40" request with no reasoning
parameter. It reported 3/3 clean, luna was relaunched on that basis, and every
run failed again immediately. A health probe that does not reproduce the
failing conditions — here, large context *and* high reasoning effort — is worse
than no probe, because it manufactures false confidence. Probe with the actual
workload.

**Confirmed by direct probe, and it is the streaming path specifically.** Three
non-streaming `POST /v1/responses` calls returned HTTP 200; three *streaming*
calls to the same model produced 89, 89 and 59 data events with the third
carrying no `response.completed` — reproducing pi's "stream ended before a
terminal response event" exactly. OpenRouter streaming was 3/3 clean over the
same window. So this is OpenAI's streaming path, not the account, the model, or
the network.

**Pack structure changed in response (2026-08-10 03:40Z).** The original
model-sequential order had a flaw this exposed: one provider's incident stalls
the entire pack. The pack now runs **model-parallel** — kimi-k3 and deepseek on
OpenRouter, luna held until the probe (`/tmp/wait_openai.sh`) reports three
consecutive clean streams. A provider problem now blocks only its own model.

**Concurrency raised 2 -> 3 per model.** The old cap was set when runs were 10
minutes long and was never re-derived. Measured: with 2 agents live the M3 Max
(14 cores) was 78% idle and the agent processes used 0.3% and 1.4% CPU — an
agent phase is almost entirely network-wait. The real constraint is not the
laptop but that agents run their own timing benchmarks and contend during those
bursts, which can make a model pick a worse optimization. That never touches
the score (arton10, sequential, exclusive) but it does change what gets
submitted, so **concurrency must be held constant across the whole pack** or it
becomes an uncontrolled variable between models.

That in turn exposed a real defect: **the agent was benchmarking on 14 cores
while being scored on 4.** The container path always got `--cpus`; the host path
had no thread limit at all, so a model could tune its threading to a machine it
will never be scored on. `run_agent.sh` now exports `OMP/OPENBLAS/MKL/NUMEXPR/
TORCH_NUM_THREADS=$CPUS` on the host path, matching both the container path and
the "4 cores" the prompts now state. The three luna runs made before this change
are a different regime and must be re-run.

**What to do instead.** A run that exhausts `sweep.sh`'s 3 attempts keeps its
last attempt on disk, and that attempt *will* be submitted and scored — a
truncated session scored as if it were the model's best effort, which
under-represents it. `benchmark/harness/failed_runs.sh` lists every run with a
non-zero `agent_exit_status`; `--delete` removes them (and their `.attempt*`
siblings) so a re-run of `sweep.sh` picks up exactly those tasks, since sweep
skips directories that already exist. Do that pass after the pack, once the
incident has cleared, and before submitting anything for verification.

**Last is not best.** `sweep.sh` keeps the *final* attempt, which is wrong when
failures are transient. A deepseek run died on `Network connection lost` after
42 minutes and 46.5k output tokens with a finished `solution.py` already on
disk; had its retries each died after two minutes, the two-minute attempt would
have been the one scored. `benchmark/harness/promote_best_attempt.sh` picks the
attempt that got furthest (output tokens, then wall time, among attempts that
produced a `solution.py`) and promotes it. Run it before `failed_runs.sh`, and
only re-run what is still weak afterwards. `sweep.sh` itself should eventually
do this inline; it was written as a separate pass because editing a running
bash script mid-pack is unsafe (bash re-reads scripts from a byte offset).

### Still open

- `mstats-kendalltau` losing 407.8 s of 600 s to neither reasoning nor tools is
  **explained**: it was a single silent reasoning block with no tool running.
  Live v2 runs show these reaching 1606 s and recovering fully (see
  `benchmark/NOTES-V2.md` §5f). Under v1's 600 s budget the run died before the
  model came back. Nothing was lost to a bug.
- Whether unsolved tasks should enter at 1.00x or be published as two separate
  numbers. 1.00x is implemented; the coverage column now makes the alternative
  easy to evaluate.
- arton11 remains `DOWN+DRAIN`.
