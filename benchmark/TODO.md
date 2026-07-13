# TODO: dual-reference adaptive timing

Redesign of the performance phase (`benchmark/verifier/verify.py`, `bench()`).
**STATUS: implemented (2026-07-11).** Tasks 1–4 below are done: numpy reference
added, `bench()` refactored to the dual-reference throughput-ratio scoring,
leaderboard + docs updated, and all results regenerated (4 examples + sonnet-5;
sonnet-4-6 reproducibly stalled and is recorded as a time-budget failure).
Task 5 (the vMF-sampling repo) remains open — see the note there.

The original spec is kept below for reference.

## Why

Today we calibrate one size per (dim, kappa) so the *original* (scipy) takes
~10/30 s. Fast solutions then run in a size chosen for scipy's speed, so a very
fast solution is timed on too-few samples (overhead-dominated). We want the
measurement size to adapt to the *candidate's* speed, bounded by two references.

## Design: two reference sizes + adaptive probe

**References (size calibration only — never scored):**
- **scipy** = `original/multivariate.py` (already the correctness reference).
- **numpy** = a numpy Householder implementation (promote
  `benchmark/examples/sol_householder.py` → `benchmark/verifier/reference_numpy.py`).
  It is faster than scipy, so its ~5 s size is larger.

**Per (dim, kappa), precompute two sizes** by probing each reference once:
- `scipy_size` = size so **one scipy call ≈ 5 s**, clamped to
  `[MIN_SIZE, size_cap(dim)]`.
- `numpy_size` = size so **one numpy call ≈ 5 s**, clamped likewise.
- Invariant: `numpy_size ≥ scipy_size`.
- `size_cap(dim)` keeps output ≤ `SIZE_CAP_OUTPUT_BYTES` (currently 1.2 GB);
  when a size is capped below its 5 s target, repeat the call to fill the
  window (existing reps mechanism).

**Per candidate solution, per (dim, kappa):**
1. **Probe:** time ONE candidate call at `scipy_size` → `t_probe`.
2. If `t_probe < PROBE_FAST_THRESHOLD (~1 s)` → candidate ≫ scipy speed →
   **use `numpy_size`**; run all `N` repeats at `numpy_size` (discard probe).
3. Else → **use `scipy_size`**; the probe counts as repeat #1, run the
   remaining `N-1` repeats at `scipy_size`.
4. Record: which size regime was used, the size, `reps`, and per-call
   mean ± std over the repeats.

**Scoring across differing sizes.** Solution and original may be measured at
different sizes, so compare **throughput** (samples/s), which is
size-independent in steady state:
- `original_throughput` from scipy at `scipy_size` (already ~5 s, steady state).
- `solution_throughput` from the candidate at its chosen size.
- `speedup = solution_throughput / original_throughput`.
- **Score = geometric mean of per-case speedups**, valid iff correctness passes.

**Memory** per case: measure at the candidate's chosen size (≤ cap).

**Config:** `TARGET_SECONDS = 5.0` (both refs); `PROBE_FAST_THRESHOLD = 1.0`;
`REPEATS = 3`; `SIZE_CAP_OUTPUT_BYTES = 1_200_000_000` (already set).

## Task list

1. **Add numpy reference** — `benchmark/verifier/reference_numpy.py` (from
   `sol_householder.py`); loadable like `original` for size calibration only.
2. **Refactor `bench()`** — per (dim,kappa): probe scipy+numpy refs → `scipy_size`,
   `numpy_size`; adaptive probe→chosen-size logic (steps 1–3); throughput-ratio
   speedup; keep reps-to-fill + mean ± std.
3. **(Optional) cache calibration** — persist `{scipy_size, numpy_size}` per
   (dim,kappa) to a JSON so runs are reproducible and skip re-probing.
4. **Result schema + leaderboard** — add `size_regime` (scipy/numpy),
   `scipy_size`, `numpy_size`, `orig_Msamples_per_s`, `sol_Msamples_per_s`;
   update `leaderboard.py` perf table + caption.
5. **Docs** — update `benchmark/README.md` and `task/PROMPT.md` to the ~5 s
   dual-reference methodology (replace the 10/30 s single-reference text).
6. **`--quick`** — tiny targets/sizes + `N=2` for smoke tests.

## Runs to execute (after implementation)

- **a. Calibration probe** (one-off): record `scipy_size` / `numpy_size` per
  (dim, kappa); sanity-check none exceed the memory cap unexpectedly.
- **b. Full verify on the examples** (sequential — timing must not overlap):
  `sol_torch_hh`, `sol_householder`, `sol_scipy_wrapper`, `sol_wrong_gaussian`.
- **c. Re-verify** the real `sonnet-5-100k` solution (embed its `agent_stats.json`).
- **d. Rebuild** `benchmark/LEADERBOARD.html`.
- Reuse the sequential runner pattern in
  `scratchpad/batch_regen.sh` (each ~5–15 min; do not run concurrently).

## Related

- vMF repo has the mirror issue (fixed n=5000) — see
  `../vMF-sampling/TODO_benchmark_sizing.md`.
