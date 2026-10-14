# Task pool — consolidated, measured

Status as of 2026-08-06. Every entry here has been **run**, not just read.
Companion files: [`SCREENING_RULES.md`](SCREENING_RULES.md) (the calibrated
rulebook), [`scipy_wide_candidates.csv`](scipy_wide_candidates.csv) (first
screen, all 50 now probed), [`scipy_blindspot_candidates.csv`](scipy_blindspot_candidates.csv)
(second screen, the 16 from previously unscreened areas).

## Selection criterion

A speedup must be **real and measurable** — comfortably more than a few
percent — but magnitude is not the goal. The selection statistic is the
**naive → best gap**: a hard-won 2x discriminates between models, an obvious
30x does not. See `SCREENING_RULES.md` for the full rationale and the two
candidates dropped *despite* 30x+ speedups for having no gap.

Reference install: scipy 1.18.0, python 3.14, macOS arm64.

## Tier S — the obvious answer is wrong or backwards

The highest-value shape. A model that pattern-matches without measuring scores
below 1x or fails correctness.

| candidate | naive | best | note |
|---|---|---|---|
| `stats.studentized_range.ppf/cdf/rvs` | **0.24x** | 14–36x | no `_ppf`; `_cdf` is a nested adaptive double integral — **63,270 integrand evals for one cdf point**. `_rvs` unoverridden, so `rvs()` is `ppf(uniform())`. scipy's own docstring says "very slow". Naive batch-bisection over scipy's cdf is 4x *slower*. |
| `signal.find_peaks_cwt` | **0.67x** | 2.07x | tempting `nanpercentile` rewrite silently falls back to `apply_along_axis` |
| ~~`interpolate.BarycentricInterpolator`~~ | **4.41x ✗** | ~~2.01x~~ | **RETRACTED 2026-08-06 — see "Retracted" below** |
| `stats.norminvgauss.ppf` | **0.35x** | 9.6–157x | same generic-`ppf` mechanism as `studentized_range` |
| `ndimage.histogram` | **0.90x** | 14.4x | three measured plateaus: 0.9x → 1.6x (bincount) → 14x (integer LUT) |
| `sparse.linalg.expm_multiply` | **0.96x** | 24.6x | flagged mechanism is a red herring; win is k-loop → one `tensordot` |
| `sparse.linalg.expm` | 1.03x | 3.81x | flagged loop is 11% of runtime; 77% is `spsolve` per-column |
| `stats.cramervonmises_2samp` | 1.05x | 5.12x | bit-exact, no caching, exact path is default |
| `stats.permutation_test` | 1.08x | 2.84x | must stay bit-reproducible — see verifier hazards |
| `linalg.pascal` | ~1.1x | 43.4x | loop fix does nothing; big-int `L@L.T` matmul must go via a recurrence |
| `stats.yeojohnson_normmax` | 1.27x | 6.25x | `inspect.getfullargspec` re-run every optimizer iteration |
| `stats.boxcox_normmax` | 1.31x | 3.65x | boxcox is monotone ⇒ presort once |
| `signal.unique_roots` | 1.37x | 3.40x | naive KD-tree batching decays to 1x as input grows |

## Tier A — real uplift, moderate difficulty

| candidate | naive | best | note |
|---|---|---|---|
| `interpolate.spalde` | 3.2–3.7x | 15x→**33x** | the only candidate whose speedup *improves* with n. `list(map(...))` re-entering the full Python wrapper per query point. Exact machine-precision verifier (both paths hit the same C evaluator). |
| `signal.lsim` | 2.2x | 9–35x | per-timestep affine recurrence → diagonalize + per-channel `lfilter`. Anti-scales with n_states (35x→2.8x from 2→40) but wins in the realistic small-order regime. |
| `stats.betabinom.ppf` | 0.73–0.84x | 28–36x | **exact integer** verifier; `cumsum`+`searchsorted` over a precomputed pmf |
| COBYLA `qradd_Rdiag`/`planerot` | — | 64% of wall time | scipy 1.18 replaced Fortran COBYLA with a **vendored pure-Python `pyprima`** port. Survives a callback-cost sweep: still 37–50% of wall time at a 1 ms/call objective. |
| `signal.detrend` | 2.51x | 5.63x | `lstsq`'s Python wrapper dominates a tiny LAPACK solve — present even at default `bp=0` |
| `io.arff.loadarff` | 3.1–4.5x | 6–9x | scipy's own source comments that row-parsing is "~80%" of runtime. Zero kwargs ⇒ trap 1 structurally impossible. Free verifier. |
| `signal.dlsim` | — | 26–29x → 2.8x | same recurrence as `lsim`, no `expm`. Secondary to `lsim`. |
| `interpolate.make_smoothing_spline` | — | 6.23x | per-element Python call in a bandwidth-3 recurrence. Needs permille tolerance. |
| `signal.ShortTimeFFT.stft` | — | 9.50x | 92% dispatch overhead, 8% actual FFT |
| `signal.ShortTimeFFT.istft` | — | 5.73x | |
| `stats.theilslopes` | — | 10.7x | `stats.quantile` full-sorts twice for an order statistic |
| `spatial.KDTree.sparse_distance_matrix` | — | 1.7→2.2x | default `output_type` runs `sum_duplicates()` though KD-tree pairs are structurally unique |
| `signal.istft` (legacy) | — | 1.72x | hard, but ceiling is only 3.1–6.5x. Good low-headroom control. |
| `signal.lombscargle` | 1.57x | 1.57x | saturating in numpy; **+1.3–1.5x more with compiled C** — the clearest v2 non-Python datapoint |

## Tier B — easy or saturating; use as controls, not discriminators

`mstats.kendalltau` (299x — but the O(n log n) fix already exists in scipy as
compiled `_kendall_dis`), `linalg.invhilbert` (31x, one obvious vectorization),
`spatial.calculate_solid_angles` (4.4–6.5x — scipy's own code comment names the
identity), `sparse.bsr_array.sum_duplicates` (8.15x, in-place mutator),
`cluster.hierarchy.to_tree` (4.33x, and 66% of its cost is array-API-compat
`_int_floor`, so likely version-fragile), `integrate.quad_vec` (2.81x, decays
to 1.47x at d=1000).

## Held back deliberately

- **`stats.genhyperbolic.ppf`, `stats.geninvgauss.ppf`** — same generic-`ppf`
  mechanism as `studentized_range`/`norminvgauss`. Once one is in the
  benchmark the insight is public and these become much easier. Reserve pool.
- **`integrate.OdeSolution.__call__`** — 3–6x, but anti-scales below 1x at
  state dim ~800 and needs `n_eval >> n_segments`. Buildable only with a capped
  grid (trap 6). Notable for disproving the prior screen's blanket "IVP is
  callback-dominated" verdict: it calls the user's ODE function zero times.
- **`io.matlab.savemat`** cell writer — ~200x, but measured only on
  fully-homogeneous cell shapes; a defensible ragged grid is an open trap-7
  question.
- **`differentiate.derivative`** — 79% array-API framework overhead vs 16% real
  work by profiling, but no naive/best prototype built. Prototype before
  committing.
- **`stats.page_trend_test`** — **183x** of real algorithmic headroom (its
  recursive pmf is a plain `np.convolve` chain), unbuildable only because
  `_pagel_state` memoizes at module scope (~600x cold/warm). **Recoverable if
  v2 runs each timed case in a fresh subprocess.**

## Closed off — do not re-screen

- **`sparse.csgraph`**: verified per-function (via `type(f).__module__`), not
  assumed. Every algorithm is a top-level Cython `def` in a compiled `.so`.
- **`spatial`** Qhull-backed hulls/triangulations, `cKDTree.query*`, and all 19
  `cdist`/`pdist` string metrics — all compiled.
- **`odr`, `linalg.interpolative`, `fftpack`** — pure delegation.
  **`constants`, `datasets`, `misc`** — no compute.
- **`ndimage` measurement functions** (`mean`, `sum_labels`, `variance`,
  `standard_deviation`, extrema) — already vectorized via bincount/argsort.
  They do *not* share `histogram`'s slow loop; they already embody its fix.
- **`optimize`**: `linear_sum_assignment`, `milp`, `_numdiff.group_columns` all
  compiled. Nelder-Mead and Powell measured genuinely tight (4.5–17 µs/call).
- **FITPACK is C, not Fortran** in 1.18 (`otool -L` shows no `libgfortran`).
  `splev`/`splint`/`sproot`/`bisplev`/`RectBivariateSpline.__call__` are
  already vectorized — `spalde` is the lone exception.

## Valuable negative results

Worth keeping because they are the traps a model would fall into:

- `signal.place_poles` — the tempting reduced-SVD fix (`_YT_real`'s target is
  provably rank<=2) measured **slower** (0.8–1.17x).
- `io.hb_write` — a genuine per-line Python `%`-format loop, but `np.savetxt`,
  `np.char.mod`, and hand-rolled digit extraction all lost to it or produced
  wrong output.
- `sparse.dok_array.__add__` (naive 34.9x / best 32.0x) and
  `integrate.tanhsinh` (naive 8.21x / best 7.26x) — large speedups, zero
  discriminative power.

## Retracted after the array-api-compat finding

**`cluster.hierarchy.to_tree` — dropped, not built.** Measured naive 3.10x /
best 4.33x, and profiling attributed **66% of its cost to array-api-compat
`_int_floor` per linkage row**, with actual object construction only ~5%. Under
the array-api-compat offset rule (above), almost all of that margin is the free
non-discriminative offset every raw-numpy submission collects; the genuine
algorithmic gap above it is roughly 4.33/3.10 ≈ 1.4x. Combined with a fiddly
object-graph verifier and likely fragility across scipy versions, it is not
worth a task slot.

## Retracted after sequential re-timing

**`interpolate.BarycentricInterpolator` — dropped.** Its 2.01x was an artifact
of contention plus small-n cases. Re-timed alone on an idle machine
(construction path, Chebyshev nodes):

| n | original | best | speedup |
|---|---|---|---|
| 200 | 0.511 ms | 0.198 ms | 2.58x |
| 1000 | 4.012 ms | 4.726 ms | **0.85x** |
| 3000 | 23.77 ms | 40.83 ms | **0.58x** |
| 8000 | 146.98 ms | 286.62 ms | **0.51x** |

The only correct implementation is *slower than scipy at every n >= 1000*, and
the naive one still overflows. There is no defensible grid — the sizes where it
wins are too small to time reliably. This is the one case so far where
contention noise changed a verdict, which is why the re-time exists.

## Sequential re-time results (idle machine, 2026-08-06)

Confirmed within noise, or better:

| candidate | under load | idle | verdict |
|---|---|---|---|
| `interpolate.FloaterHormannInterpolator` | 153x | **98x → 184x**, rising with n | confirmed, and it scales *up* |
| `stats.boxcox_normmax` | naive 1.31 / best 3.65x | naive 1.28 / best **3.61x** | confirmed |
| `integrate.quad_vec` | 2.81x | naive 1.62 / best **2.67x** | confirmed |
| `interpolate.BarycentricInterpolator` | 2.01x | **retracted** (above) | overturned |

Not re-measured — their probe scripts are importable modules that print nothing
when run standalone (`lombscargle`, `find_peaks_cwt`, `detrend`). Their numbers
remain load-contaminated estimates.

## Caveats on every number here

Single prototypes, one agent each, mostly timed with several agents running
concurrently. These are **headroom estimates, not achievable scores** — the only
verified numbers in the repo are the five built tasks in `benchmark/results/`.
A sequential re-time of the marginal candidates on an idle machine is the
outstanding check.
