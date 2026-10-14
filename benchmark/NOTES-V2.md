# Notes: what a proper (unbudgeted) v2 run requires

Started 2026-08-09. Companion to `NOTES.md`. This file records the defects in
the current results that a v2 run has to fix, and the infrastructure work that
has to land first. Keep entries dated; delete what turns out to be wrong.

**The ordered plan derived from these notes lives in `../V2_PLAN.md`.** This
file is the evidence; that file is what to do about it.

---

## 1. The deepseek row is an *assisted* run — it needs an asterisk

`deepseek-v4-flash-0731-pi-uncapped` (cluster score **3.626x**, arton10) is the
only one of four deepseek attempts that ended on its own terms, and it got
there with **outside help**. It is not a clean model-vs-model measurement and
must not be published in the same column as the other rows without this note.

**What went wrong.** DeepSeek wrote an infinite rejection loop into its own vMF
sampler — a misplaced `- correction` term inside the `dim_minus_one` multiply
in Wood's rejection condition, so no proposal was ever accepted. Any test
script it then ran (`rvs(kappa=100, size=50)` at dim 8 or 64) simply never
returned. Reproduced independently on the host.

**Why the harness could not recover.** `pi` has **no per-tool-call timeout**. A
child that never returns blocks the agent until the wall clock expires, so the
run reports `time_budget_exceeded` and looks like "the model was too slow" when
it was actually deadlocked. See `[[agent-phase-budget-traps]]`.

| run | stop_reason | wall | reasoning | tool | out tok | score |
|---|---|---|---|---|---|---|
| `-pi` (600 s) | time_budget_exceeded | 600.0 | 343.6 | 220.4 | 36,885 | incorrect |
| `-pi-retry` (600 s) | time_budget_exceeded | 600.0 | 425.5 | 172.6 | 34,067 | incorrect |
| `-pi-1800s` | time_budget_exceeded | 1800.0 | 591.3 | 1189.3 | 67,491 | 3.085 |
| `-pi-uncapped` (7200 s) | **completed** | 3377.7 | 363.6 | 3012.0 | 46,279 | **3.626** |

Read the last two columns across the rows: as the budget grew, reasoning time
stayed flat (~340-590 s) while tool time went 220 s → 3012 s. **Extra budget
bought testing, not thinking.** The uncapped run used only 46 k of its 400 k
token budget — the clock, not the tokens, was always the binding constraint,
and the clock was being eaten by hangs.

**The assistance.** I ran an external watchdog (`scratchpad/probe/watchdog.sh`)
that killed python children whose cwd was exactly that workspace and which had
spun >50% CPU for longer than a threshold. That watchdog is what made "let it
run to completion" reachable. Two caveats on it:

- Threshold was retuned live (300 s → 180 s → 900 s). At 180 s it began killing
  *legitimate* work — KS and timing runs against the deliberately slow
  reference scipy — so **at least one valid measurement was destroyed** before
  I raised it. The 3.626x is not affected (it was measured later, on the
  cluster, from the final `solution.py`), but the agent's own trajectory was
  perturbed.
- No other model in the pack got a watchdog. That asymmetry is the whole
  problem.

**Fix for v2:** a per-tool-call timeout inside the harness, applied uniformly
to every run. Then a hang costs one tool call instead of the whole budget, and
no model needs babysitting. This is the single highest-value harness change
outstanding, and it should land **before** the bigger kimi-k3 run.

---

## 1a. Kimi-K3 fails the opposite way: reasoning-bound, not hang-bound (2026-08-09)

The v1 35-task sweep for `kimi-k3-pi` produced a solution on **20/35** tasks.
Luna produced 35/35 at the identical tier. The 15 misses are **not** deepseek's
hang pathology — they are the clock running out mid-thought:

| task | wall | reasoning | tool | unaccounted | out tok | tool calls |
|---|---|---|---|---|---|---|
| `cut-tree` | 600 | 598.5 | 0.2 | 1.3 | 446 | 5 |
| `stft-forward` | 600 | 598.7 | 0.1 | 1.2 | 721 | 10 |
| `stft-inverse` | 600 | 598.8 | 0.4 | 0.8 | 897 | 11 |
| `yeojohnson-normmax` | 600 | 595.7 | 0.3 | 4.0 | 9,827 | 10 |
| `boxcox-normmax` | 600 | 594.0 | 4.5 | 1.5 | 20,090 | 18 |

Kimi burns **~590 of 600 s reasoning and <30 s on tools** in nearly every run,
succeeded or failed, with only 4-34 tool calls in ten minutes. Where deepseek's
tool time ballooned to 3012 s, kimi's barely moves. Same wall, opposite cause:
deepseek was blocked, kimi is simply slow to emit.

That means **the 600 s clock is measuring token-emission latency, not
capability**, and it does so unevenly across models — a structural penalty on
high-reasoning models that no amount of re-running fixes. This is the
strongest argument yet for dropping the wall clock in v2. Kimi's `rvs` row has
the same signature: `time_budget_exceeded` with 35 k of 100 k tokens unused.

Two anomalies to keep an eye on, neither yet explained:

- `mstats-kendalltau` lost **407.8 s of 600 s to neither reasoning nor tools**
  (185.9 reasoning + 6.3 tool). No error in the run log. Unaccounted wall time
  at that scale needs a cause before v1 kimi numbers are published.
- `factorial` and `norminvgauss-ppf` ended `stop_reason: harness_error`;
  `factorial` emitted 439 tokens in 596.9 s of reasoning. Also unexplained.

---

## 1b. Two harness bugs found while verifying the sweeps (2026-08-09)

Both were silent — they produced results that looked like *model* failures.

**(a) `run_agent.sh` aborted before writing `run_meta.json`.** The stray-reaper
added on 2026-08-07 ends in a pipeline whose last real command is `lsof`, and
**`lsof` exits 1 when it has nothing to report** — the normal case. Under
`set -euo pipefail` that status propagated out of the command substitution and
killed the script at that line, skipping the `run_meta.json` write. Every host
run since that edit lost its metadata (70 runs).

The damage is downstream: `cluster/submit.sh` defaulted `task=rvs` whenever
`run_meta.json` was absent, so 33 kimi/GLM runs were verified **against the vMF
rvs task**. They failed with `AttributeError: solution.py must define a
top-level callable 'rvs'` — which reads as a broken solution, not a broken
manifest. Array 2167328 was cancelled and resubmitted as 2167340.

Fixes: `|| true` around the reaper substitution (with a comment saying why it
must stay), and `submit.sh` now **hard-errors** on a real run with missing /
empty / unknown `task` instead of quietly assuming rvs. Metadata for the 33
runs was reconstructed (agent phase itself was unaffected — `solution.py` and
`agent_stats.json` were already on disk); those files carry a `"backfilled"`
key recording why.

Lesson worth keeping: a default that is *correct for the historical case*
(everything used to be rvs) becomes a silent corruptor the moment the repo goes
multi-task. Prefer failing loudly over defaulting.

**(b) `/tmp` in the verify container is a 4 GB tmpfs.** `apptainer
--containall` hands the job a private memory-backed `/tmp`. `loadarff`, whose
fixture is a multi-GB temp ARFF file, died with `OSError: [Errno 28] No space
left on device` **in the timing phase only** — correctness passed, so the row
came back `correct=True, score=None`, again looking like a solution problem.
`verify_job.sh` now binds `/tmp` to node-local `/scratch` (343 GB free, real
disk, so it does not eat into the 8 GB the solution is allowed).

---

## 1c. Luna's 35-task baseline, scored on arton10 (2026-08-09)

Array 2167017, all 35 COMPLETED, whole-node exclusive. **32 scored, geomean
9.86x, median 4.46x**; 27 of 32 above 1.5x, one below 1.0x.

| tier | tasks |
|---|---|
| >100x | floater-hormann 1387.6, betabinom-ppf 1082.8, cvm-2samp 141.9 |
| 10-100x | invhilbert 95.6, invpascal 88.8, pascal 83.1, mstats-kendalltau 78.9, dlsim 47.1, lsim 28.6, spalde 23.6, kmeans2-pp 23.3, unique-roots 14.9, stft-forward 14.5, stft-inverse 10.6 |
| 2-10x | theilslopes 7.9, ndimage-histogram 4.5, expm-multiply 4.1, find-peaks-cwt 3.7, permutation-test 3.2, solid-angles 3.1, lfilter 3.0, make-smoothing-spline 2.8, detrend 2.6, cut-tree 2.4 |
| 1-2x | quad-vec 1.81, studentized-range 1.65, legacy-istft 1.63, boxcox-normmax 1.38, yeojohnson-normmax 1.36, kdtree-sparse-distance 1.25, sparse-expm 1.06 |
| <1x | factorial 0.96 |
| failed | norminvgauss-ppf (NameError), lombscargle (see below), loadarff (infra, re-running) |

**The quick smoke numbers were not predictive of the full scores** — quick mode
under-measures badly: floater-hormann 906.7 → 1387.6, betabinom-ppf 100.1 →
1082.8, cvm-2samp 60.5 → 141.9. Use `--quick` only as a crash gate, never as an
estimate.

**`lombscargle` regressed between quick and full**: it passes in quick mode but
fails the full correctness set on `Nf=1 output frequency: shape (1,),
expected ()` — a scalar-vs-1-element-array edge case the reduced case list does
not exercise. Genuine solution bug, correctly caught.

---

## 1d. Coverage-adjusted scoring is mandatory (2026-08-09) — IMPORTANT

v1 35-task sweep, all scored on arton10, exclusive. Solutions produced:
**luna 33/35, kimi 20/35, GLM 12/35.** Because the three models completed
*different subsets*, a geomean over each model's own subset is not a
comparison — it is a comparison of how much each model gave up on.

| model | geomean on its own subset | geomean on the 8-task common set |
|---|---|---|
| luna | 9.54 (n=33) | **28.65** |
| kimi | **20.69** (n=20) | 17.81 |
| GLM | 9.66 (n=12) | 7.37 |

**Kimi's own-subset geomean (20.69) beats luna's (9.54), and the ranking
reverses on the common set (17.81 vs 28.65).** Kimi only finished the tasks it
found tractable, so its average is computed over an easier set — pure
survivorship bias. Any leaderboard that averages per-model subsets will rank
the model that quits most often the highest.

**Rule: report coverage (`n` solved of 35) alongside every geomean, and rank on
a common set.** Consider scoring an unsolved task as 1.0x (no speedup) rather
than dropping it, which makes coverage part of the score instead of a hidden
free parameter.

Per-task on the common 8 (luna / kimi / GLM):

| task | luna | kimi | GLM |
|---|---|---|---|
| floater-hormann | 1387.62 | 813.63 | 329.49 |
| betabinom-ppf | 1082.77 | 1311.21 | 1618.62 |
| cvm-2samp | 141.87 | 2.68 | 1.02 |
| dlsim | 47.08 | 27.23 | 1.02 |
| find-peaks-cwt | 3.69 | 4.93 | 1.00 |
| permutation-test | 3.19 | 4.88 | 3.79 |
| solid-angles | 3.07 | 4.09 | 3.10 |
| kdtree-sparse-distance | 1.25 | 1.32 | 1.33 |

Note GLM's 1.00-1.02 on `cvm-2samp`, `dlsim`, `find-peaks-cwt`: it shipped
something correct that is not actually faster than the reference. Those are
*worse* than a failure for scoring purposes — they enter the geomean as
"solved" while contributing nothing.

**`norminvgauss-ppf` is the standout inversion**: luna failed it outright
(NameError from the truncated run), while kimi scored **2947x** and GLM
**4144x**. Both build a CDF table once per unique `(a, b)` and invert it by
interpolation, replacing scipy's per-query Brent root-find over a numerically
integrated pdf. Legitimate — the "does not delegate" interface check passes;
the `anticheat.suspicious_substrings` hits on both are **false positives**
caused by the docstring naming `scipy.stats.norminvgauss.ppf`. Worth tightening
the detector to ignore comments and docstrings so real hits stay visible.

`loadarff` re-verified cleanly at **3.31x** after the `/tmp` fix, confirming
that failure was infrastructure. `kimi-k3-pi__lombscargle` fails the same
`Nf=1` shape edge case luna's does.

---

## 2. Five task prompts state budgets that are not the ones enforced

`rvs`, `entropy`, `fit`, `logpdf`, and `pdf` each carry this line under
`## Constraints`:

> - Budget: 1,000,000 output tokens and 1800 seconds of wall-clock time. When
>   either runs out you are stopped, and whatever `/workspace/solution.py`
>   contains at that moment is what gets verified — write a working baseline
>   early and improve it incrementally.

Nothing enforces that. The `*-pi` tier every published row was produced at is
`MAX_TOKENS=100000`, `MAX_SECONDS=600` — **10x fewer tokens and 3x less time
than the prompt promises.** So every model in the main pack was told it had
30 minutes and a million tokens, and was actually killed at 10 minutes and
100 k. Any model that paced itself against the stated numbers was
systematically mismanaged, and the "write a baseline early" advice was tuned to
the wrong horizon.

The 36 newer wide-scipy tasks already do the right thing:

> The coding-agent budget is controlled by the harness. Whatever valid
> `/workspace/solution.py` exists when the run ends is the submission.

**Fix for v2:** replace the stale `Constraints` bullet in those five prompts
with the harness-agnostic wording. Note that this changes the prompt, so v2
`rvs` numbers are **not** comparable to the existing `rvs` leaderboard — v2 is
a new regime and needs the whole pack re-run, same as
`BENCH_SIZE_CAP_BYTES` (see `NOTES.md`).

---

## 2a. Sequencing decision (2026-08-09)

Changing the prompts breaks comparability with every existing `rvs` row, so v2
does **not** start yet. Order agreed:

1. **Finish v1 first** — kimi-k3 and GLM-5.2 on **`rvs`**, at the unchanged
   `*-pi` tier (`EFFORT=high`, `MAX_TOKENS=100000`, `MAX_SECONDS=600`) and the
   unchanged prompt, so the rows drop straight into the existing pack.
2. **Then move to v2** — prompts rewritten, budgets dropped, agent phase on
   Daytona, whole pack re-run.

Do not "improve" the v1 prompt or budget while (1) is running; that is exactly
the mistake v2 exists to make deliberately rather than accidentally.

### Related trap: host vs cluster is *also* two regimes

`benchmark/results/*.json` still holds the old **host** numbers
(`platform = macOS-...`, `python 3.14.6`), and they run 3-4x higher than the
same solution measured on arton10:

| run | host (macOS, py3.14) | arton10 (Linux, py3.12) |
|---|---|---|
| `kimi-k3-pi` | 43.156 | 10.422 |
| `claude-fable-5-pi` | 42.403 | 11.415 |
| `glm-5-2` | 4.697 | 2.493 |

arton10 is the regime going forward (it is the only one that can be made
exclusive). The `NOTES.md` "verify ON THE HOST" recipe describes how the
2026-07-14 pack was produced and is **superseded** for new rows. When the
leaderboard is rebuilt, rebuild it from the cluster results, not from the
stale local ones.

---

## 3. What "proper v2" means

Two independent changes, both needed:

1. **No budget *mentioned*** — prompts stop quoting numbers at the model
   (item 2 above).
2. **No budget *applied*** — the agent phase runs to completion instead of
   being cut off. The agent phase is untimed by design (only the verify phase
   is scored), so a wall-clock cap was never measuring anything we care
   about; it was only ever a cost control and a hang backstop.

Dropping the cap is only safe once the hang backstop exists somewhere else —
hence the per-tool-call timeout in item 1. Cost then needs a different control:
a token ceiling generous enough not to bind (deepseek's uncapped run cost
$0.48 and used 46 k tokens), plus a hard outer kill measured in hours purely as
a runaway guard, not a budget the model is expected to plan against.

Open question to decide before the run: whether "run to completion" means the
model's own stop, or a stop-when-not-improving criterion. Current evidence says
models stop on their own well inside any sane outer bound.

---

## 4. Daytona for the agent phase

Agent runs currently execute **on the laptop with sandboxing disabled**
(`SANDBOX=host` — `run_agent.sh` prints a warning to that effect). That is what
allowed the process leak: three orphaned children survived 15-30 h at 100% CPU
each, because `agent_runner.py` killpg's its own process group and a child that
starts a new session escapes it. `run_agent.sh` now reaps strays whose cwd is
exactly the run workspace, but that is a patch, not isolation. Unbudgeted runs
make this worse — a hang with no wall clock is unbounded.

**Daytona fits the agent phase and not the verify phase.** From the 2026-08-07
research (`[[sandbox-platform-choice]]`):

- **Agent phase — works.** Documented zero-egress (`networkBlockAll`),
  declarative builder pins scipy/numpy into reusable snapshots, no
  session-length cap. ~$125-620/month for ~50 runs/day of 30-120 min.
  Caps: 4 vCPU / 8 GB per sandbox, and concurrency is bounded by a tier-wide
  vCPU pool (Tier 1 = 10 vCPU total), so parallel runs need **Tier 2+**.
- **Verify phase — does not work.** Daytona documents *allocated* vCPU (cgroup
  quota on shared hosts): no pinning, no cpuset, no dedicated-vCPU tier, no
  published CPU model, no noisy-neighbour statement. For a score that *is* a
  wall-clock ratio, that is disqualifying. Also note Daytona went
  closed-source June 2026; the public repo is unmaintained.

So the v2 topology is **Daytona for agents, Slurm `--exclusive` on arton10 for
scoring** — which also relieves arton10 contention, since agent runs stop
competing for the cluster. On the isolation axis nothing else is better: E2B
(Firecracker) has stronger security isolation but no CPU exclusivity either,
Modal is explicitly burstable, Fly.io is the only product documenting a
dedicated-CPU mode and only as "best-effort".

### Setup work, in order

1. **Per-tool-call timeout in the harness** — blocks everything else. Without
   it, an unbudgeted run in a sandbox is an unbounded run in a sandbox.
2. **Daytona snapshot** — python 3.12 + numpy/scipy/torch matching the verify
   image (`benchmark/Dockerfile`), with the `pi` CLI and the task workspace
   layout baked in. Pin versions; a drifting agent-phase image is fine for
   correctness but confuses the "what did the model actually see" record.
3. **`SANDBOX=daytona` backend** in `run_agent.sh` / `agent_runner.py`,
   alongside the existing `host` and `container` paths. Must still emit
   `agent_stats.json` in the same shape, and must pull `solution.py` back out.
4. **Tier 2+ account** if agent runs are to go parallel — Tier 1's 10 vCPU pool
   allows ~2 concurrent 4-vCPU sandboxes.
5. **Secrets**: API keys stay env-var-injected, never in config files
   (`configs/README.md`). Confirm Daytona's env injection does not persist keys
   into the snapshot.

Unaffected by all of this: verify stays on arton10, sequential, `--exclusive`,
default `BENCH_SIZE_CAP_BYTES`, so v2 agent-phase changes do not disturb
cross-run timing comparability. See `[[arton-cluster-topology]]` for why
scoring cannot move off arton10 (arton11 is hardware-identical but
`DOWN+DRAIN`; arton12 is AMD).

---

## 5. What implementation found that these notes did not (2026-08-10)

Written while implementing `../V2_PLAN.md`. Two of these change how earlier
sections should be read.

### 5a. `harness_error` is a transient upstream failure, and it used to destroy
the run bundle

§1 left `factorial` and `norminvgauss-ppf` ending in `harness_error` as an
unexplained possible fourth failure mode. It is now identified. The very first
smoke-test run of the new harness reproduced it:

```
[03:51 4.0k tok] ❌ OpenAI API error (520): 520 status code (no body)
[runner] done: harness_error | 3990 out tok | $0.12 | 231.7s
[runner] solution.py present
```

A Cloudflare 520 from the provider, mid-session. `pi` gives up, and
`agent_runner.py` exits 2. Under `set -euo pipefail` that aborted
`run_agent.sh` **before** the `run_meta.json` write — so the run had a good
`solution.py` and no metadata, and `submit.sh` could not tell which verifier to
route it to. This is structurally the same bug as the stray reaper's `lsof`
exit status (§1b): a non-zero status from something incidental killing the
script before its bookkeeping.

Two smoke runs in a row hit a 520; three consecutive short probes to the same
route immediately afterwards all succeeded, as did probes to the openrouter
route. So it correlates with long multi-turn sessions, not with the route being
down — which means v2 will see far more of it than v1 did, because v2 runs are
much longer.

Consequences for reading the v1 numbers: a `harness_error` row is **not**
evidence about the model. It is a provider hiccup that the harness handled
badly. Any v1 run with that stop reason should be discounted, not scored.

### 5b. A legitimate tool call is completely silent while it runs

Measured directly, since the stall guard's design depends on it. `pi` brackets
tool calls with `tool_execution_start` / `tool_execution_end`. A 90-second
`sleep` produced exactly one `tool_execution_update`, at t+0, and then nothing
for 90 seconds:

```
   4.9s  tool_execution_start
   4.9s  tool_execution_update
  94.9s  tool_execution_end
```

So "no output for N seconds" cannot by itself distinguish a hung tool from a
slow one, and the guard has to time from the start event with a threshold above
the slowest legitimate call. This is also why §1's "hung tool call" and "slow
model" were indistinguishable in the stats: at the stream level they genuinely
look identical, and only the elapsed time inside a single bracketed tool call
separates them.

Also worth recording: the phase classifier in `event_phase()` sends every `pi`
`message_*` event to `reasoning` because the flattened type string contains
"message". Only the `tool_execution_*` and `turn_end` events land in `tool`.
The reasoning/tool split in §1a is therefore coarser than it looks — it is
"time inside a bracketed tool call" versus "everything else", not a clean
model-versus-machine split.

### 5c. The config-beats-environment trap fires again

§1b recorded `kimi-k3-pi.sh` hardcoding `export TASK="rvs"`, which would have
turned a 35-task sweep into 35 runs of `rvs`. The same trap fired again during
v2 implementation, on a different knob: `SMOKE_MAX_SECONDS=120` was ignored
because the config pinned `MAX_SECONDS=7200`, and a 2-minute smoke test
launched with a 2-hour clock.

`run_agent.sh` sources `CONFIG` **after** the environment, and its own header
documents that precedence, so a bare assignment winning is technically
correct behavior. It is still a trap, because every other knob in the pipeline
reads the other way. Every knob in the `*-v2.sh` configs is now
`${VAR:-default}`. Treat a bare `export` in a config file as a bug.

### 5d. Coverage-adjusted scoring, measured

§1d argued this from the 8-task common set. With the change implemented, the
full-suite effect on v1's own cluster results:

| model | solved-only geomean | full-suite geomean | coverage |
| --- | --- | --- | --- |
| gpt-5.6-luna | 9.54x | 8.39x | 33/35 |
| kimi-k3 | 20.69x | 5.65x | 20/35 |
| glm-5.2 | 9.66x | 2.18x | 12/35 |

kimi drops from first to second, which is what the common-set analysis in §1d
already implied (luna 28.65x vs kimi 17.81x on the 8 shared tasks).

### 5e. Daytona is deferred, and §4 should be read accordingly

The API authenticates and `pi` is an npm package, so §4's snapshot is
buildable. It was not built: Daytona changes where the agent works, not what is
measured, and Tier 1's ~2 concurrent sandboxes match the concurrency the laptop
already runs at. The isolation concern in §4 — host runs execute with
permission and sandbox checks disabled — is real and remains unaddressed.

### 5f. Silence is not a hang: legitimate gaps reach 27 minutes

§5b established that a running tool is silent for its whole duration. Live v2
runs showed something stronger and more dangerous: **the model stream itself
goes silent for tens of minutes with no tool running, and recovers.**

Measured across nine concurrent v2 runs in their first half hour — largest gap
between consecutive events, all of which recovered normally:

| run | max gap | note |
| --- | --- | --- |
| kimi-k3 cut-tree | **1606 s** (26.8 min) | then emitted 48.1k tokens at once |
| kimi-k3 betabinom-ppf | 889 s | |
| deepseek cut-tree | 601 s | |
| kimi-k3 boxcox-normmax | 430 s | |
| deepseek betabinom-ppf | 273 s | |
| luna cut-tree | 234 s | |

The kimi cut-tree run sat at 6% CPU with **zero child processes** for 26.8
minutes, looking indistinguishable from a dead session, then delivered a 48k
token block and carried on. This is the reasoning-bound profile from §1a taken
to its limit: with no budget and effort=high, one reasoning block can run for
half an hour.

**Consequence for the stall guard.** A stream-silence guard is still worth
having — the alternative is burning the full 7200 s runaway guard on a genuinely
dead stream — but its threshold cannot be short. A 300 s threshold, which was
briefly the default, would have killed four of the nine live runs above, all
healthy. It was corrected to 3600 s before any run picked it up.

The asymmetry to keep in mind whenever this is tuned: a false positive kills a
healthy run and corrupts the result; a false negative wastes some wall clock
and corrupts nothing. Tune far to the safe side. And note the sample above is
half an hour of nine runs — the true tail of legitimate silences is longer than
1606 s, not shorter.

This also almost certainly explains the v1 `mstats-kendalltau` run that "lost
407.8 s of 600 s to neither reasoning nor tools", listed as unexplained in
`../V2_PLAN.md`. It was not lost. It was one silent reasoning block, and under
v1's 600 s budget the run died before it ever came back.
