# Screening rules, calibrated against 45 measured probes

Written 2026-08-06, after prototyping and timing all 45 untested entries in
[`scipy_wide_candidates.csv`](scipy_wide_candidates.csv). Result: 21 build,
9 maybe, 15 drop.

Everything here is **empirical**. Each rule cites the candidate that taught it.
The point of the file is that the previous screen was static — it read code and
predicted mechanisms — and its mechanism predictions were wrong at least eight
times. Screen by measuring, not by reading.

## What we are selecting for

A good task needs a **real, measurable speedup** — comfortably more than a few
percent, but "10x or nothing" is the wrong frame. A hard-won 2x is a better
benchmark task than an obvious 30x.

The selection statistic is the **naive → best gap**:

- `naive` = the obvious first attempt. Vectorize the visible loop, batch the
  obvious call. Written in ten minutes without deep thought.
- `best` = what you get after profiling past the obvious and thinking.

| naive | best | verdict |
|---|---|---|
| ~1x or below | clearly above | **excellent** — discriminates between models |
| already high | ~= naive | **saturating** — everyone maxes it, no signal |
| ~1x | ~1x | no headroom |

Two candidates were dropped *despite huge speedups* because careless and
careful implementations landed in the same band: `dok_array.__add__`
(naive 34.9x, best 32.0x) and `integrate.tanhsinh` (naive 8.21x, best 7.26x —
the careful version was slower). Under a pure-magnitude bar both would have
been built, and both would have been bad tasks.

The best two found are the ones where **the obvious answer is actively wrong**:

- `signal.find_peaks_cwt` — naive **0.67x**. The tempting `nanpercentile`
  rewrite is slower than scipy, because `nanpercentile` with per-row-varying
  NaN counts silently falls back to `apply_along_axis`.
- `interpolate.BarycentricInterpolator` — naive **4.41x but incorrect**. The
  one-shot `(n,n)` product produces `inf` weights at n>=2000.

## The traps — all seven observed, not hypothesised

Check every one of these *before* investing in a prototype.

1. **Non-default kwarg gate.** Headroom exists only behind a kwarg the default
   path never sets. Killed `special.factorial` (built as a task, scored
   **0.795x**), `special.stirling2` (7.29x behind `exact=True`),
   `special.perm` (6.71x, and `exact=True` is scalar-only so it cannot even be
   posed as a batch task). Worst case `mstats.spearmanr`: the true default
   `axis=None` ravels 2-D input away before the slow loop, and `axis=0` then
   raises `AxisError` on a plain ndarray unless you also pass
   `nan_policy='omit'` — a live bug in scipy 1.18.0.

2. **Module-scope memoization.** The cost vanishes on the second call, so it
   cannot be timed. Measured: `stats.mannwhitneyu` (`_mwu_state`, keyed on
   `(n1,n2)`) **230x** cold/warm; `stats.page_trend_test` (`_pagel_state`)
   **~600x**. Test by timing the identical call twice in one process.
   `page_trend_test` is the most painful loss in the sweep — **183x** of real
   algorithmic headroom (its recursive pmf is a plain `np.convolve` chain),
   forfeited purely to the cache. **Per-case subprocess isolation in the v2
   harness would recover it.**

3. **Numeric ceiling from a compiled inner.** `special.roots_hermite` (85% in
   compiled `airy()`, ceiling 1.07x), `linalg.logm` and
   `linalg.fractional_matrix_power` (77–91% LAPACK — hand C will not beat
   Accelerate), `SphericalVoronoi.calculate_areas` (compiled
   `sort_vertices_of_regions` >50%).

4. **The runtime cap.** `stats.ks_2samp`: `special.binom(n1+n2, n1)` overflows
   float64 near `n1+n2 ~ 1020`, and scipy then silently falls back to the
   asymptotic formula with only a warning. Slow-path runtime caps at ~0.15 s
   regardless of implementation. Always check that the slow path can be made
   slow *enough* before believing a scaling story.

5. **Numerical instability caps the grid.** `interpolate.KroghInterpolator`:
   node error goes 1e-15 (n=30) → 6.9e-4 (n=50) → 1e17 (n=80) → 1e138 (n=200).
   There is no n where the O(n²) loop is slow enough to matter and the result
   is still meaningful.

6. **Anti-scaling.** Speedup *shrinks* as the grid grows, because something
   else grows faster. `linalg.expm_cond`: 4.5x at n=24 falling to ~1.2x at
   n=64, because its last line is an O(n⁶) exact SVD on the n²×n² Kronecker
   matrix. Always probe at least two sizes and report the direction.

7. **Atypical input grid.** Real vectorization that evaporates at the parameter
   ratios the function's own docs use. We choose the grid, so this one is
   self-deception rather than a kwarg problem, and it is the easiest way to
   manufacture a fake task. `signal.closest_STFT_dual_window`: 1.18x at
   doc-realistic hop, 28x at tiny hop. `mstats.rankdata`: 1.2–1.6x on tie-free
   data, up to 141x tie-heavy. `optimize.approx_fprime`: ~7x with a no-op
   objective, ~1x once the objective costs more than 10–15 µs/call, which any
   realistic objective does.

## Anti-rules — heuristics that failed

**"Low Python fraction means no headroom" is FALSE.** This was in the original
protocol and it is wrong. `stats.theilslopes` profiles >70% non-Python and
still had a **10.7x** algorithmic win: the pairwise-slope matrix is already
vectorized, and the real cost was `scipy.stats.quantile` doing a full sort —
sometimes twice — when only an order statistic is needed. A low Python fraction
rules out *interpreter-overhead* wins. It says nothing about *algorithmic* ones.

**Static mechanism predictions are unreliable.** Cases where the screen's stated
mechanism was wrong, found by profiling:

| candidate | screen said | actually |
|---|---|---|
| `sparse.linalg.expm` | `_fragment_2_1` diagonal loop | that loop is 11%; 77% is `spsolve` per-column overhead |
| `sparse.linalg.expm_multiply` | `_exact_inf_norm` overhead | red herring — fixing it is 0.97x; win is the k-loop → one `tensordot` |
| `theilslopes`/`siegelslopes` | pairwise-slope Python loop | already vectorized; win is redundant sorts |
| `signal.find_peaks_cwt` | CWT convolution loop | 73% is `_filter_ridge_lines`'s percentile loop |
| `signal.lombscargle` | already Cython | scipy 1.18 rewrote it in pure Python/numpy |
| `stats.yeojohnson_normmax` | "weaker sibling, control only" | best in its batch at 6.25x |
| `integrate.tanhsinh` | "effectively a reject" | 7–8x available, but saturating |
| `cluster.hierarchy.to_tree` | Python object construction | construction is ~5%; 66% is array-API-compat `_int_floor` per row |

**Tiering under-predicts.** `linalg.invpascal`'s `kind='lower'` path was tiered
the lesser prize and scored **345–497x** in the built task, against 19–24x for
the headline `symmetric` path.

## The array-api-compat offset — a systematic bias in every probe number

Found 2026-08-06 while building the `theilslopes` task, and it very likely
inflates other numbers in this file.

Many scipy 1.18 functions route their internal array operations through
array-api-compat (`array_namespace()`, `xp.sort`, `xp.triu`, `xpx.at`,
`xp_promote()`, ...). A prototype written in plain numpy silently drops that
entire dispatch layer, and so measures **the dispatch overhead plus whatever
real optimization it made**, as one combined number.

Measured on `theilslopes` at n=3000:

| what | time | ratio |
|---|---|---|
| decorated public `theilslopes` | 0.5817 s | — |
| undecorated `_robust_slopes` | 0.5827 s | 0.998 — **the decorator costs ~0%** |
| plain-numpy port of the same algorithm | 0.330 s | **1.77x for free** |

So the `@_axis_nan_policy_factory` decorator was NOT the cost, as first assumed
— the per-operation array-api dispatch was. A raw-numpy reimplementation gets
~1.77x before doing anything clever.

Two consequences:

1. **Probe numbers for array-api-dispatched targets are overstated by roughly
   this factor.** `theilslopes`'s headline 10.7x is realistically ~6x of genuine
   sort-elimination on top of a ~1.77x offset. Still a good task — but the
   headline was measuring two things at once.
2. **This offset is real headroom but NOT discriminative.** Every raw-numpy
   submission collects it regardless of insight, which is the
   `dok_array.__add__` failure mode. A task whose *entire* margin is the
   dispatch offset should be dropped; a task with a genuine algorithmic gap
   *above* the offset is fine.

Candidates whose measured mechanism was explicitly array-api framework overhead,
and which therefore need this separated out before being trusted:
`cluster.hierarchy.to_tree` (66% in `_int_floor`), `integrate.tanhsinh`
(`_RichResult`/array-API framework — already dropped as saturating),
`differentiate.derivative` (79% framework overhead, never prototyped).

**Procedure**: when the target uses array-api-compat, time three things, not
two — the public function, the undecorated inner function, and a plain-numpy
port of the *unchanged* algorithm. The third minus the second is the free
offset; only what exceeds it is the task.

## Positive predictors — what actually produced wins

Ranked by how often they showed up.

1. **Generic dispatch / validation overhead, paid per call or per iteration.**
   The single most common real mechanism. `yeojohnson_normmax`
   (`inspect.getfullargspec` re-run every optimizer iteration), `signal.detrend`
   (`lstsq`'s Python wrapper dominating a tiny LAPACK solve — present even in
   the default `bp=0` case), `integrate.tanhsinh` (`_RichResult`/array-API
   framework), `to_tree` (`_int_floor` per linkage row),
   `make_smoothing_spline` (per-element Python call inside a bandwidth-3
   recurrence), `ShortTimeFFT.stft` (92% dispatch, 8% actual FFT).

2. **A per-item Python loop whose iterations have no data dependency.**
   `expm_multiply` (k-loop → `tensordot`), `ShortTimeFFT` (per-segment →
   batched `rfft`), `ndimage.histogram` (per-label → integer lookup table).

3. **Redundant work scipy does unconditionally.** `theilslopes` (full sort for
   an order statistic, twice), `boxcox_normmax` (re-sorts per iteration though
   boxcox is monotone, so `sort(boxcox(x,λ)) == boxcox(sort(x),λ)`).

4. **A compiled equivalent already living elsewhere in scipy.**
   `mstats.kendalltau` — 299x, because the O(n log n) `_kendall_dis` used by the
   non-masked sibling can just be called. Real, but an easy task.

## Verifier hazards found

- **Bit-reproducibility of RNG.** For `permutation_test`, the obvious
  `argsort(rng.random(...))` vectorization is statistically valid but **not**
  bit-equivalent to `rng.permutation()`. Only `rng.permuted(tiled, axis=-1)` on
  a `Generator` matches. The task must mandate `rng=np.random.default_rng(seed)`
  — an int seed or `None` resolves to legacy `RandomState`, which has no
  batching escape hatch.
- **Optimizer sensitivity.** `make_smoothing_spline`'s auto-lambda path needs a
  few-permille tolerance, not machine epsilon.
- **Ill-conditioned regions must be excluded.** `BarycentricInterpolator`
  extrapolation differs by ~0.3 between two legitimate scipy runs with
  different rng seeds. The grid must also be Chebyshev-distributed —
  random-uniform overflows scipy's *own* implementation at n>=2000.
- **Iteration-count nondeterminism.** For anything iterative, prove the win is
  per-iteration and not early stopping. `boxcox_normmax` passed: counts differ
  by ±1–6 but **symmetrically**, 25% exact match, ~5% mean difference.
- **Structural comparison.** Sparse results need shape/dtype/nnz/canonically-
  sorted-data comparison, not dense equality. `to_tree` returns a linked object
  graph, which is fiddly to compare at all.
- **Exact-integer paths** must compare as Python ints / object dtype, never
  float-tolerant.

## Procedure for the next screen

Do not propose a candidate you have not run. For each one, record:

1. wall time at two sizes (does the slow part actually dominate, and grow?)
2. `cProfile` on one large call (where does time really go — not where the
   docstring suggests)
3. cold vs warm in the same process (trap 2)
4. that DEFAULT kwargs reach the slow code (trap 1)
5. that the slow path can be made slow enough to measure (trap 4)

That is five cheap measurements and it kills most traps at screen time instead
of after a prototype has been written.
