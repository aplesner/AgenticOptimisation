# Working notes

Running scratchpad of non-obvious facts about this benchmark. Started 2026-08-05.
Keep entries short and dated; delete what turns out to be wrong.

See also **`NOTES-V2.md`** — the deepseek row is an *assisted* run, five task
prompts quote budgets that are not the ones enforced, and both are fixed by an
unbudgeted v2 run on Daytona.

## Comparability of leaderboard rows (IMPORTANT)

`score_geomean_speedup` is only comparable across rows that were verified with
the **same `BENCH_SIZE_CAP_BYTES`**. The cap sets the per-call output-size
ceiling used to calibrate the timing window, so a bigger cap measures a fast
solution on more samples (further into steady state) and yields a *higher*
speedup for the same code.

| rows | cap | dim=2048 `numpy_size` |
|---|---|---|
| everything except `claude-fable-5-pi`/`-low` | 1.2 GB (default) | 73,242 |
| `claude-fable-5-pi` (42.40x), `claude-fable-5-low` | 3 GB | 183,105 |

**Fable's 42.40x therefore carries an asterisk** — it is not measured on the
same footing as the 5-6x cluster below it. New runs are verified at the
**default 1.2 GB** so they compare against the main pack.

## Verify recipe used for the current main pack (2026-07-14 batch)

**The main pack was verified ON THE HOST, not in the container.** Evidence:
every recent `results/*.json` records `platform =
macOS-26.5.2-arm64-arm-64bit-Mach-O` and `python 3.14.6`. A container run would
report Linux + python 3.12 (see `Dockerfile`). And `podman machine list` on this
box reports **`LAST UP: Never`** — the VM has never been started.

So `run_verify.sh` (which shells out to podman) is NOT how these rows were
produced. To add a comparable row, call the verifier directly on the host:

```sh
python3 benchmark/verifier/verify.py \
    --solution benchmark/runs/<run>/workspace/solution.py \
    --original original/multivariate.py \
    --agent-stats benchmark/runs/<run>/workspace/agent_stats.json \
    --run-name <run> --out benchmark/runs/<run>/result.json
cp benchmark/runs/<run>/result.json benchmark/results/<run>.json
python3 benchmark/leaderboard.py benchmark/results benchmark/LEADERBOARD.html
```

Host stack matches the recorded runs exactly: python 3.14.6, numpy 2.4.1,
scipy 1.18.0, torch 2.13.0. Note this loses the container's `--network=none`
isolation, but `refload.py` still imports `solution.py` from an empty temp dir,
so the no-sibling-files guarantee holds. **If you ever want the container path,
`podman machine start` first and expect all timings to shift — that is a new
measurement regime and old rows would not be comparable.**

- **verify runs must be sequential** — they measure wall-clock throughput, so
  two concurrent verifies contaminate each other. Agent phases may run in
  parallel; verify phases may not. Also keep other CPU-heavy work (including
  subagents that benchmark things) off the host during a verify.

## Agent-phase tier used by the main pack

`*-pi` rows = `HARNESS=pi PROVIDER=openrouter EFFORT=high MAX_TOKENS=100000
MAX_SECONDS=600 SANDBOX=host`. `*-low` rows are the same with `EFFORT=low`.
New models are added at the `-pi` tier so they land in the comparable set.

## Model ids resolved on OpenRouter (2026-08-05)

| asked for | resolved id | added to OR | price in/out per Mtok |
|---|---|---|---|
| deepseek v4 flash "from august" | `deepseek/deepseek-v4-flash-0731` | 2026-07-31 | $0.09 / $0.18 |
| kimi k3 | `moonshotai/kimi-k3` | 2026-07-16 | $3.00 / $15.00 |

Also present but *not* used: `~deepseek/deepseek-v4-flash-latest` (moving alias,
added 2026-08-01 — not reproducible, so rejected for a leaderboard row) and
`deepseek/deepseek-v4-flash` (the older 0423 snapshot). User picked the pinned
0731 snapshot.

## Provider auth status (2026-08-05)

- `OPENAI_API_KEY` **works** on `POST /v1/responses` with `gpt-5.6-luna`
  (HTTP 200, verified with a dummy request). An older note claiming this
  sk-proj key 401s on `/v1/responses` is **stale**. `/v1/models` lists
  `gpt-5.6-luna`, `-sol`, `-terra`.
- Native-OpenAI luna is wired as `configs/gpt-5-6-luna-openai.sh`
  (`HARNESS=pi PROVIDER=openai MODEL=gpt-5.6-luna`), smoke-tested end-to-end.
  `pi` is preferred over `codex` here because it reports per-message `usage`,
  so tokens+cost survive even a budget kill. `TASK` is the knob to override.
- `OPENROUTER_API_KEY` and `ANTHROPIC_API_KEY` set.
- `cline` still non-functional on this host (Node v26.5.0 cannot spawn its
  bundled `.cline` binary). Use `pi` for OpenRouter runs.

## Gate the user set for the scipy-expansion work

Benchmarks for newly-found scipy targets are to be driven by `gpt-5.6-luna`
via OpenAI — **or** by `deepseek/deepseek-v4-flash-0731` instead, if DeepSeek
scores **>3x geomean** on the vMF rvs leaderboard. Record the DeepSeek score
here when it lands so the choice is auditable.

- DeepSeek V4 Flash 0731 vMF rvs geomean: **no valid score in 2 attempts**
  (attempt 1 = no solution; retry = correctness FAIL at dim=2).
- **Decision: driver stays `gpt-5.6-luna` via OpenAI**
  (`configs/gpt-5-6-luna-openai.sh`). DeepSeek does not clear the >3x gate —
  it never produced a scoring solution at this tier, so the gate is not merely
  unmet but unmeasurable. Revisit only if DeepSeek is re-run at a larger budget,
  and note that would be a different tier.

### Run log: deepseek-v4-flash-0731-pi (attempt 1, 2026-08-05)

**Outcome: `time_budget_exceeded`, `solution.py` MISSING → no score.**
36,885 output tokens, 30,953 of them reasoning, $0.19, full 600 s consumed
(343.6 s reasoning / 220.4 s tool).

Not a wrong answer — it ran out of clock mid-investigation. The log shows a
competent but slow exploration: benchmarked numpy vs torch primitives
(concluded "numpy beats torch here — numpy 2.4's randn is fast, torch is
single-op overhead heavy"), measured Wood rejection acceptance rates (all
>=0.69 across the range), tried a vectorized Best–Fisher for dim=2 and caught
that it was wrong, then went looking for numpy's exact von Mises reference —
and the budget expired before it ever wrote the file. **84% of its output
tokens were reasoning tokens**, which is the proximate cause: it spent the
budget thinking rather than committing a solution.

Kept as an honest result at the comparable tier. One same-budget retry was run
(repo precedent: `glm-5-2-high-retry`), since a first-ever run of a model can
also fail transiently. Do NOT raise the budget for this model alone — that
would break tier comparability with the rest of the pack.

### Run log: deepseek-v4-flash-0731-pi-retry (attempt 2, 2026-08-05)

**Outcome: solution produced, `correct = False` → no score.**
34,067 output tokens, $0.23, 600 s consumed (425.5 s reasoning / 172.6 s tool)
— reasoning share rose to ~71% of wall time vs attempt 1.

Failure is narrow and diagnostic: **3 of 31** distribution cases failed, all at
**dim=2** (kappa 1, 50, 1000). In every one the projection onto `mu` passes
while both random-direction projections return **exactly p = 0.0**:

```
dim=2 kappa=1.0    ks_pvalues [0.098898, 0.0, 0.0]  retry [0.289282, 0.0, 0.0]
dim=2 kappa=50.0   ks_pvalues [0.171778, 0.0, 0.0]  retry [0.470226, 0.0, 0.0]
dim=2 kappa=1000.0 ks_pvalues [0.548312, 0.0, 0.0]  retry [0.390488, 0.0, 0.0]
```

That signature — right along `mu`, wrong perpendicular to it — means the dim=2
fast path produces the correct marginal angle distribution but does not rotate
correctly into `mu`'s frame. Dims 3–2048 all passed. Ironically attempt 1's log
shows it *had* tried a vectorized Best–Fisher for dim=2 and caught that it was
wrong ("The vectorized BF is faster but wrong"); the retry shipped that same
class of bug without catching it.

Lesson for the task prompt: dim=2/3 dispatch is the recurring trap in this task
(the existing `sol_householder.py` example is also slower than scipy at dims
2–3). A model that only sanity-checks at high dim will pass 28/31 and score
nothing.

### Run log: kimi-k3-pi (2026-08-05)

Produced `solution.py` (8.8 kB). 35,137 output tokens (22,477 reasoning),
$0.79, also hit the 600 s wall. Self-reported "strong baseline: 47.5x geomean"
mid-run; **verified 43.16x** — the model's own claim was optimistic by ~10% but
broadly honest. Only the offline verifier's score counts.

**Verified: `correct = True`, geomean 43.156x at the default 1.2 GB cap.**
This is the **highest like-for-like score on the board** — fable's 42.40x was
measured at the easier 3 GB cap (see the comparability section above). It also
wins clearly on memory: ~144–297 MB peak-RSS growth per case vs the original's
~458–562 MB, i.e. it avoids scipy's O(dim^2) rotation working set.

## Leaderboard bookkeeping (learned 2026-08-05)

`leaderboard.py` does two things that surprise you if you only count files:

1. `PUBLICATION_EXCLUDED_RUNS = {"example-torch-hh", "example-torch-hh-inplace"}`
   — 2 result files are deliberately dropped from the published page.
2. Rows are **grouped by model identity** `(model, harness, effort)` x task, and
   within a group the **latest timestamp wins** per task.

So the two DeepSeek runs collapse into a single model row showing FAIL (the
retry shadows attempt 1). Both JSONs are kept in `results/` for the audit trail
but only one row renders. "34 files -> 32 results, 31 models" is correct, not a
bug. **Consequence: you cannot show two attempts of the same model+harness+effort
as separate rows** — to do that you would need to vary the identity tuple.

## Wide-SciPy tasks: built + first luna results (2026-08-05)

Five tasks built from the `SCIPY_WIDE.md` build-first list. Each has
`task/<t>/{PROMPT.md,sources.txt}` and `verifier/verify_<t>.py`, and each
verifier was proven with a faithful-passthrough probe (must score ~1x), a
deliberately-wrong probe (must fail the gate) and mostly a delegation cheater
(must hard-fail the AST check despite perfect output).

Harness generalization that made this possible:
- `task/<t>/sources.txt` declares which pinned file(s) to copy into the agent
  workspace. **Absent → the historical `multivariate.py` default, byte-identical**,
  so the published rvs results stay reproducible.
- `run_verify.sh` + `cluster/verify_job.sh` now map task → verifier AND → pinned
  original.
- `refload.load_original_module_attr(path, package, attr)` execs any pinned
  SciPy file under the right `__package__`. All 5 targets load; rvs regression
  checked.
- `original/PINNED.json` records upstream path, package, scipy version, sha256
  and line count for every pinned file.

**First results — `gpt-5.6-luna` via native OpenAI, 100k/600 s, EFFORT=high,
verified on the HOST (not arton):**

| task | geomean | shape of the result |
|---|---|---|
| `invpascal` | **94.98x** | symmetric 19.6–23.7x; **`lower` 345–497x** |
| `kmeans2-pp` | **46.56x** | 16x @k=300 → 77.6x @k=1000 (clean O(k²)→O(k)) |
| `lfilter` | 3.56x | FIR 2.6–5.0x; IIR guard 0.998x (no regression) |
| `cut-tree` | 2.91x | skewed/single 8.4–10x; **balanced/ward only 1.3–1.4x** |
| `factorial` | **0.795x** | one case at **0.026x** sank it — see below |

All five passed the correctness gate. Total agent cost $1.46.

### Lessons from these five

1. **`invpascal`'s big win came from the path the screen called the lesser
   prize.** `kind='lower'` (already O(n²), "smaller headroom") yielded 345–497x
   because the scalar `comb()` calls fall to a recurrence, while the headline
   O(n³) `symmetric` path only gave ~20x. The screen's tiering was inverted here.
2. **`factorial` is a bad task and should be demoted.** Its headroom lives
   behind the non-default `exact=True`, AND the original is genuinely *fast*
   when the unique-count is low (43 Msamples/s at 25 uniques) — so the
   "optimization" is a pessimization there (0.60x). luna won big on
   dense-large (7.05x) but regressed to **0.026x** on a small dense array
   (size 3000), a ~38x slowdown from per-call overhead. The geomean punished it
   correctly. This is the calibration trap from the wide screen, realized.
3. **`cut-tree`'s score is dominated by tree shape.** Exactly as predicted:
   single-linkage/skewed gives ~10x, ward/balanced ~1.35x. Any future score for
   this task is really a statement about the linkage-method mix in the grid.
4. **The `lfilter` IIR regression guard worked** — it is recorded with
   `scored: False` and came in at 0.998x, proving luna batched FIR without
   gutting the compiled IIR path.

### leaderboard.py needed fixing for non-rvs tasks

Publishing these initially **crashed** `leaderboard.py` with `KeyError: 'dim'`:
`TASKS` was a hardcoded list (unknown tasks warned and were silently coerced to
`rvs`) and `perf_detail` assumed every perf row has rvs's `dim`/`kappa`. Fixed
by registering the new tasks and adding a `case_cells()` fallback that labels a
case from `label`/`case`/`kind` plus whatever shape keys exist. If you add
another task, **register it in `TASKS`** or its rows get mislabeled as rvs.

## SciPy candidate expansion

`benchmark/candidates/README.md` inventories `original/multivariate.py`
(73 non-vMF public methods → 27 Tier A / 21 Tier B). The wider SciPy tree is
screened separately in `benchmark/candidates/SCIPY_WIDE.md` +
`scipy_wide_candidates.csv` (2026-08-05: 50 deduplicated candidates,
25 Tier A / 25 Tier B). Installed reference for that sweep: scipy 1.18.0 at
`/opt/homebrew/lib/python3.14/site-packages/scipy` — wheel-relative citations,
**no pinned hash**, so re-confirm line numbers when pinning a task source.

Headline from the wide screen: 29 of 50 candidates are **exactly** verifiable
(9 of those have a free oracle — `math.factorial`, the compiled `_kendall_dis`,
legacy `signal.stft`, etc.) and only 1 needs statistical verification. Moving
outward from `_multivariate.py` makes verifiers *cheaper*, not harder.

## Measured probe of all 45 untested candidates (2026-08-06)

Every remaining entry in `scipy_wide_candidates.csv` was prototyped and timed:
read the real implementation, run the trap checks, write a genuine
non-delegating reimplementation, time it back-to-back against scipy at 2-4
scales with a correctness gate. **Result: 21 build / 9 maybe / 15 drop.**

Per-candidate JSON is in the session scratchpad
(`scratchpad/probe/*.json`, aggregated to `all_probes.json`); the durable
distillation is **[`candidates/SCREENING_RULES.md`](candidates/SCREENING_RULES.md)**
— read that before running another screen. It records the seven traps with the
candidate that taught each one, the heuristics that **failed**, and the four
mechanisms that actually produced wins.

Two findings that change how we pick tasks:

1. **Magnitude is the wrong selection statistic; the naive→best gap is the right
   one.** `dok_array.__add__` (naive 34.9x, best 32.0x) and `integrate.tanhsinh`
   (naive 8.21x, best 7.26x — the careful version was *slower*) were dropped
   despite huge speedups, because careless and careful implementations land in
   the same band. They would have been bad tasks. Conversely
   `signal.find_peaks_cwt` (naive **0.67x**, best 2.07x) and
   `interpolate.BarycentricInterpolator` (naive 4.41x but **incorrect** — `inf`
   weights at n>=2000) are the best-shaped tasks found, because the tempting
   answer is a regression or is wrong.

2. **"Low Python fraction means no headroom" is false**, and it was in our own
   protocol. `stats.theilslopes` profiles >70% non-Python and still had a 10.7x
   algorithmic win (`stats.quantile` full-sorts, twice, for an order statistic).
   A low Python fraction rules out *interpreter* wins only.

Caveat on the numbers: single prototypes, one agent each, timed with up to six
agents running concurrently. Treat them as headroom estimates, not achievable
scores — only the built tasks have verified numbers. A sequential re-time of the
marginal candidates on an idle machine is still outstanding.

### Blind spots now being screened (2026-08-06)

`SCIPY_WIDE.md` lists its own honest gaps; all are now under a measured screen
(`scratchpad/probe/screen_*.json`): the ~130 `rv_continuous`/`rv_discrete`
distribution classes and the generic `rv_generic` machinery; `scipy.optimize`
beyond the public wrappers plus the pure-Python `_ivp` Runge-Kutta integrators;
`sparse.csgraph` and the rest of `spatial`; `signal` LTI/state-space and the
`interpolate` FITPACK wrappers; and the never-opened subpackages (`odr`, `io`,
`differentiate`, `linalg.interpolative`, `fftpack`, plus `ndimage` and `special`
beyond what was already covered). Unlike the first screen, **a candidate may not
be proposed unless it has been run** — five cheap measurements per candidate,
listed at the end of `SCREENING_RULES.md`.
