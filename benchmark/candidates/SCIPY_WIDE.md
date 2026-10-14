# Wide SciPy candidate screen

This is the second source snapshot for the candidate inventory. The first
([`README.md`](README.md)) covered only the pinned `original/multivariate.py`.
This one screens the rest of the installed SciPy tree using the same seven
candidacy rules and the same Tier A / Tier B / exclude semantics.

Per-candidate detail is in
[`scipy_wide_candidates.csv`](scipy_wide_candidates.csv).

## Provenance and scope

- Reference install: **scipy 1.18.0** at
  `/opt/homebrew/lib/python3.14/site-packages/scipy` (python 3.14, macOS arm64).
  Unlike the first snapshot there is **no pinned file hash** — these are
  wheel-relative citations, so re-confirm line numbers against whatever source
  gets pinned into a task directory.
- Produced by five parallel static screens plus two sub-fork peer reports, then
  deduplicated and re-reviewed here. Line numbers, dispatch reachability and
  deprecation status were independently spot-checked for the top candidates
  (see [Spot-check results](#spot-check-results)).

### Screened

| Area | Screen |
|---|---|
| `scipy.stats` (excluding `_multivariate.py`) | `_stats_py`, `_morestats`, `_hypotests`, `_mannwhitneyu`, `_page_trend_test`, `_correlation`, `_mstats_basic`, `_resampling`, `_survival`, `_entropy`, `_covariance`, `_fit`, `qmc`, `contingency` |
| `scipy.spatial` + `scipy.cluster` | `distance`, `transform`, `KDTree`, `SphericalVoronoi`, `procrustes`, `cluster.hierarchy`, `cluster.vq` |
| `scipy.signal` + `scipy.fft` + `scipy.ndimage` | `_signaltools`, `_spectral_py`, `_short_time_fft`, `_peak_finding`, `windows`, filter design, `fft` helpers, `ndimage` measurements/filters/morphology/interpolation |
| `scipy.linalg` + `scipy.sparse` | `_special_matrices`, `_matfuncs`, `_expm_frechet`, `_matfuncs_sqrtm`, `_matfuncs_inv_ssq`, solvers/decompositions, `_bsr`, `_dok`, `_coo`, `_lil`, `sparse.linalg` matfuncs |
| `scipy.interpolate` + `scipy.optimize` + `scipy.integrate` + `scipy.special` | `_rgi`, `_bsplines`, `_polyint`, `_bary_rational`, `_rbfinterp`, `_numdiff`, public optimizers, quadrature + IVP, `_basic`, `_orthogonal`, `_logsumexp`, `_spherical_bessel` |

### NOT screened (honest gaps)

- **`scipy.stats` distribution implementations.** The ~130 `rv_continuous` /
  `rv_discrete` subclasses in `_continuous_distns.py` / `_discrete_distns.py`
  and their `_pdf`/`_cdf`/`_ppf`/`_stats`/`_munp` methods were never enumerated.
  This is by far the largest unscreened surface in SciPy and is the natural
  third snapshot.
- **`scipy.signal` LTI / state-space.** `lti`, `dlti`, `lsim`, `impulse`,
  `step`, `freqresp`, `place_poles`, `ss2tf`/`tf2ss` and friends appear in
  neither the candidate nor the reject lists.
- **`scipy.optimize` beyond the public solver wrappers.** `curve_fit`, `nnls`,
  `root`/`root_scalar` scalar methods, `milp`, `linear_sum_assignment`, and the
  pure-Python `minimize` methods (Nelder-Mead, Powell, COBYLA/COBYQA) were not
  individually reviewed.
- **`scipy.sparse.csgraph`** other than `laplacian` and `validate_graph`
  (shortest paths, traversal, matching, reordering are all unreviewed — most are
  probably Cython, but that is an assumption, not a finding).
- **`scipy.interpolate` FITPACK wrappers** (`splrep`/`splev`/`bisplrep`,
  `UnivariateSpline` family) — assumed Fortran-dominated, not verified.
- **Entirely unvisited subpackages**: `constants`, `datasets`, `io`, `odr`,
  `fftpack` (legacy), `differentiate`, `linalg.interpolative`, `misc`.

## Disposition

| Disposition | Count | Meaning |
|---|---:|---|
| Tier A | **25** | Recommended targets: scalable work on a reachable code path, plausible headroom, buildable verifier |
| Tier B | **25** | Viable controls/expansion targets, but low-headroom, awkwardly shaped, expensive to verify, or gated on a caveat |
| **Total deduplicated candidates** | **50** | From 60 raw entries across seven reports |
| Reject entries recorded | **144** | Across the five primary screens; each entry often covers a whole function family |

Dedup accounting: the five primary screens proposed 49 candidates
(stats 12, spatial/cluster 4, signal/fft/ndimage 11, linalg/sparse 10,
interp/optimize/integrate/special 12). `scan_stats_fork1.json` (4) is a strict
subset of `scan_stats.json`. `scan_special_peer.json` (5) duplicates
`scan_interp.json` entries 6, 7, 9, 10, 11 — its extra value is the caveats,
which are folded into the CSV `notes`. `scan_integrate_peer.json` (2) duplicates
`quad_vec` and contributes **one** new candidate (`tanhsinh`/`nsum`
`_pair_cache`). 49 + 1 = **50**.

Where the peer reports disagreed with their parent, the reconciliation is
recorded in the CSV. The only substantive conflict was the `mannwhitneyu` line
number (126 vs 104) — **both are right**: 104 is
`_MWU.build_u_freqs_array`, 126 is the O(maxu²) loop inside it.

## Tier A by subpackage

### cluster (2)

- `scipy.cluster.hierarchy.cut_tree` — `bisect.insort_left` per node plus a
  full `pre_order()` subtree re-walk for every internal node; union-find over
  `Z` is `O(n log n)`.
- `scipy.cluster.vq.kmeans2` (`minit='++'`) — `_kpp` recomputes `cdist` from
  *all* chosen centers every iteration (`O(k²Nd)`) instead of updating one
  running per-point nearest-center distance array (`O(kNd)`).

### interpolate (4)

- `RegularGridInterpolator.__call__` (`cubic`/`quintic`/`pchip`) — builds a
  brand-new 1-D spline object per query point per dimension just to evaluate it
  once.
- `make_smoothing_spline` — three pure-Python `O(n)` banded-matrix loops
  re-executed on every GCV objective evaluation.
- `BarycentricInterpolator` — `O(n²)` barycentric weights as `n` Python
  iterations each doing an `O(n)` `np.prod`.
- `FloaterHormannInterpolator` — `n` Python iterations each allocating fresh
  arrays via `np.delete` + `np.prod` on tiny slices.

### linalg (4)

- `invpascal` — **triple**-nested Python loop of arbitrary-precision `comb()`
  calls, `O(n³)`, where a Pascal recurrence is `O(n²)`.
- `pascal` — `O(n²)` `comb(i, j, exact=True)` calls instead of one addition per
  entry from the previous row.
- `invhilbert` — `O(n²)` Python loop with three `comb()` calls per entry.
- `expm_cond` — `expm_frechet_kronform` calls the full `O(n³)` `expm_frechet`
  once per each of `n²` basis matrices: `O(n⁵)`.

### ndimage (1)

- `histogram` — routes through `labeled_comprehension` with SciPy's own fixed
  `_hist` callback, calling `np.histogram` once per label instead of one
  `digitize` + `bincount`.

### signal (4)

- `lfilter` (FIR path, `len(a)==1`) — `np.apply_along_axis(np.convolve)`, i.e.
  one Python-level convolution call per 1-D slice.
- `ShortTimeFFT.stft` — one FFT per time segment in a Python loop, where the
  legacy `_spectral_helper` already does `sliding_window_view` + one batched FFT.
- `ShortTimeFFT.istft` — one inverse FFT per segment plus manual overlap-add
  slicing.
- `find_peaks_cwt` — pure-Python ridge-line tracking with per-row linear
  nearest-neighbour re-search, plus one `scoreatpercentile` call per column.

### sparse / sparse.linalg (2)

- `sparse.linalg.expm` (upper-triangular path) — `_fragment_2_1` assigns
  diagonal and superdiagonal entries **one scalar at a time** into a sparse
  matrix, per squaring step.
- `bsr_array.sum_duplicates` — a hand-written Python port of a compiled
  `_sparsetools` routine (says so in a comment), where COO already uses
  `lexsort` + `add.reduceat`.

### special (2)

- `factorial` (`exact=True`) — a full-array boolean-mask scatter per unique
  value: `O(N·U)` instead of `O(N log N)`.
- `stirling2` (`exact=True`) — two `np.nditer` passes doing one Python dict
  lookup per element.

### stats (6)

- `siegelslopes` — `n` medians of size-`n` vectors; the docstring itself names
  the unimplemented `O(n log n)` algorithm.
- `theilslopes` — dense `n×n` slope matrix plus a full `O(n² log n)` sort to
  read two order statistics.
- `mstats.kendalltau` — `O(n²)` Python list-comprehension pair counting, where
  the non-masked sibling uses the compiled `O(n log n)` `_kendall_dis`.
- `mstats.rankdata` — rescans the whole array once per tied group: `O(n·t)`.
- `mannwhitneyu` (`method='exact'`) — `O(maxu²)` sequential recurrence with
  per-iteration overflow checks; admits an FFT/DP convolution.
- `page_trend_test` (`method='exact'`) — dict-memoized recursion where a
  forward array DP convolution belongs.

## Strongest finds — build these first

Ranked on the four stated weights: algorithmic (not constant-factor) headroom,
a cheap deterministic verifier, empirical confirmation, and a clean
single-function boundary matching the existing one-file `solution.py` contract.

### 1. `scipy.linalg.invpascal`

The best headroom-to-verifier-cost ratio in the screen. A genuinely
triple-nested pure-Python loop making `O(n³)` arbitrary-precision
`scipy.special.comb` calls, collapsible to `O(n²)` integer additions via the
Pascal recurrence. `exact=True` and `kind='symmetric'` are both **defaults**, so
no unusual invocation is needed. The oracle is exact integers, so the verifier
is an `array_equal` over a grid of `n` (including `n > 34`, which switches to
`object` dtype) — near-zero verifier engineering. Free function of a single
scalar argument, so it drops straight into the existing contract. The one
weakness is that there is no batch dimension: `n` is the only knob.

### 2. `scipy.cluster.hierarchy.cut_tree`

The only candidate with **measured** superlinear scaling
(0.024 / 0.074 / 0.271 / 0.90 s at n = 500 / 1000 / 2000 / 4000 — about 3.4× per
doubling, consistent with `O(n²)`). Two independent `O(n²)` mechanisms stack:
`bisect.insort_left` list insertion and per-node `pre_order()` subtree re-walks.
The fix is a real algorithmic rewrite (union-find over `Z`), the output is a
large integer matrix so the verifier is exact array equality, and the input grid
(random `Z` from `single`/`complete`/`ward` linkage) gives both balanced and
skewed topologies for free. Public free function, default path, no kwargs
needed.

### 3. `scipy.special.factorial(..., exact=True)`

Cheapest verifier in the entire screen: `math.factorial` per element, exact
bigint equality — no reference reimplementation and no statistical machinery.
The headroom is a genuine complexity change (`O(N·U)` → `O(N log N)` via argsort
plus segmented cumulative product), and the same `_factorialx_array_exact`
helper backs `factorial2`/`factorialk`, so one task covers three functions. The
input grid has two independent knobs (array size and duplication density), which
is exactly what defeats shape-specific cheating. Requires the non-default
`exact=True`.

### 4. `scipy.signal.lfilter` (FIR path)

Two **free** independent oracles, which is rare: the compiled
`_sigtools._linear_filter` path invoked with `a=[1]`, and a direct FFT
convolution. Verifier engineering is therefore nearly zero. The defect is a
`np.apply_along_axis` fallback issuing one `np.convolve` per 1-D slice, so the
speedup scales with channel count — a rich shape grid (filter length × signal
length × channel count × `axis` position × `zi` presence × dtype) with no
statistical component anywhere. Clean free function, ordinary usage.

### 5. `scipy.cluster.vq.kmeans2` (`minit='++'`)

The second **measured** result (0.011 / 0.029 / 0.127 / 0.537 s for
k = 50 / 100 / 200 / 400 at fixed N — about 49× for 8× k, i.e. `k²`), and the
fix is the textbook k-means++ formulation, so the target is unambiguous. The
verifier is unusually strong precisely because the algorithm is a deterministic
function of the RNG stream: a correct optimization must consume exactly one
`rng.uniform()` per iteration `i ≥ 1` and produce bit-identical indices, which
makes bit-exact comparison both possible and cheat-proof. Needs the non-default
`minit='++'`.

### Deliberately just below the line

- **`scipy.interpolate.RegularGridInterpolator.__call__`** has arguably the
  largest per-call Python waste in the screen (a full spline *constructor* per
  query point per dimension) and SciPy's own comment concedes it is hard to
  vectorize. Held back only because it is a class method, so it needs a wrapper
  to fit the one-function contract.
- **`scipy.linalg.expm_cond`** has the biggest asymptotic win found anywhere
  (`O(n⁵)` → `O(n³)`–`O(n⁴)`) and reaches multi-second wall time at tiny `n`,
  which is a *feature* for calibration. Held back because it has the weakest
  oracle of the top group: any independent reference is essentially the same
  `O(n⁵)` computation, so the verifier is the original implementation.
- **`scipy.ndimage.histogram`** is the one `labeled_comprehension` caller that
  escapes the rule-4 callback exclusion (the callback is SciPy's own `_hist`),
  with exact integer counts and three clean knobs.

## Do not bother

Negative results, recorded so nobody re-derives them.

- **`scipy.spatial.transform.Rotation` and `RigidTransform` are dead ground in
  1.18.** This subtree was a rich source of pure-Python array work in older
  SciPy. It is now dispatched through `select_backend()` / `backend_registry` to
  a compiled Cython backend (`scipy.spatial.transform._rotation_cy`, a `.so`);
  every method body in `_rotation.py` is a one-line delegation to
  `self._backend.<method>(...)`. The pure-Python array-API backend
  (`_rotation_xp.py`) is reached only for non-NumPy array libraries or for
  batched rotations with more than one leading dimension. That covers `apply`,
  `as_*`/`from_*`, `__mul__`, `__pow__`, `inv`, `mean`, `reduce`,
  `align_vectors`, `magnitude`, `approx_equal`, and the whole `RigidTransform`
  surface. `RotationSpline` is not compiled but is already fully vectorized with
  its only loop bounded by `MAX_ITER = 10`.
- **`scipy.integrate` is a weak hunting ground.** `trapezoid`, `simpson`,
  `cumulative_trapezoid` and `cumulative_simpson` are array-API vectorized with
  no Python loop over the scaling dimension. Everything adaptive or iterative
  (`cubature`, `qmc_quad`, `tanhsinh`, `nsum`, all the IVP solvers) is dominated
  by calls to the user's function, and the loops that remain are bounded by
  fixed constants (RK stages 3–12, `NEWTON_MAXITER`, `maxlevel` ≈ 10) rather
  than growable dimensions. `newton_cotes` cannot be calibrated at all —
  equally-spaced weights go numerically unstable past N ≈ 14–20, which is why
  only 14 orders are hardcoded. `romb` is already `O(N)` total. Only `quad_vec`
  survives, and only under a rule-4 exception (below).
- **The `roots_*` / `eval_*` orthogonal-polynomial families are LAPACK/cephes
  ground.** Every `eval_*` is a direct passthrough to a compiled
  `_ufuncs.eval_*`. Every `roots_*` except one routes through
  `_gen_roots_and_weights`, dominated by a single
  `scipy.linalg.eigvals_banded` LAPACK call; the surrounding Python is `O(n)`
  vectorized and negligible at any timeable `n`. The **sole** exception is
  `roots_hermite` for `n > 150`, whose asymptotic path is pure Python/NumPy with
  one compiled `airy()` call per Newton step — and even that yields only a
  constant factor and needs the most expensive verifier in the screen.
- **Compiled-dominated by delegation** (recorded in the reject lists, ~144
  entries): `KDTree`/`cKDTree`, `distance.cdist`/`pdist`/`squareform`/
  `directed_hausdorff`, `cluster.hierarchy.linkage` and every `cy_*` wrapper
  (`fcluster`, `cophenet`, `inconsistent`, `leaders`, `optimal_leaf_ordering`,
  …), `cluster.vq.vq`, `gaussian_kde`, `weightedtau`, `somersd`,
  `qmc.discrepancy`, `linalg.expm`/`sqrtm`/`funm` (all three moved into
  compiled extensions in 1.18), the Sylvester/Lyapunov/Riccati solvers,
  `toeplitz`/`circulant`/`hankel` (`as_strided` + copy),
  `lil_array` indexing, `coo_array.sum_duplicates`, all of `scipy.fft`, the
  `ndimage` filter/morphology/interpolation kernels, and `ndimage.label`.
- **Deprecated, so a poor target regardless of headroom**:
  `scipy.spatial.distance_matrix` is deprecated in 1.18 in favour of
  `distance.cdist` and slated for removal in 1.20. It *does* contain a real
  Python row-loop, but the "ideal" fix is literally a one-line call to the
  compiled function replacing it. None of the 50 Tier A/B candidates carries a
  deprecation marker.
- **Plotting-shaped, excluded on the spirit of rule 4**:
  `cluster.hierarchy.dendrogram` / `_dendrogram_calculate_info` is genuinely
  deep pure-Python recursion under `no_plot=True`, but the function's public
  contract is plotting.

## Verifier cost

Verifier engineering, not solution difficulty, is the binding constraint on
expanding this benchmark. Grouped by what it actually costs to build one:

### Cheap — exact deterministic comparison (29 candidates)

An `array_equal` / tight `allclose` against the original, or better, against a
stdlib or already-compiled oracle. Build these first.

The cheapest sub-group needs **no reference implementation at all** because an
independent oracle already exists:

| Candidate | Free oracle |
|---|---|
| `special.factorial` / `factorial2` / `factorialk` | `math.factorial` (exact bigint) |
| `special.perm` | `math.perm` |
| `special.stirling2` | recurrence `S(n,k) = k·S(n-1,k) + S(n-1,k-1)` |
| `signal.lfilter` (FIR) | compiled `_sigtools._linear_filter` with `a=[1]` |
| `mstats.kendalltau` | compiled `_kendall_dis` via `stats.kendalltau` |
| `mstats.rankdata` | non-masked `stats.rankdata` |
| `signal.ShortTimeFFT.stft` | legacy vectorized `signal.stft` / `_spectral_helper` |
| `sparse.linalg.expm` (triangular) | `scipy.linalg.expm(A.toarray())` |
| `linalg.invpascal` / `pascal` | independent Pascal recurrence in exact integers |

### Medium — needs a reference reimplementation (12 candidates)

The verifier must either re-run the original implementation as the oracle or
reimplement it: `RegularGridInterpolator`, `make_smoothing_spline`,
`BarycentricInterpolator`, `expm_cond`, `ShortTimeFFT.istft`, `signal.istft`,
`lombscargle`, `expm_multiply`, `boxcox_normmax`, `yeojohnson_normmax`,
`logm`. `expm_cond` is the worst of these: the reference *is* the `O(n⁵)`
original, so verification cost grows as fast as the thing being measured.

### Medium-cheap — free mathematical invariant (8 candidates)

An independent physical/mathematical identity supplements or replaces the
reference: `SphericalVoronoi.calculate_areas` (areas sum to `4πr²`),
`FloaterHormannInterpolator` and `KroghInterpolator` (interpolation-at-nodes
exactness), `logm` and `fractional_matrix_power` (`expm(logm(A)) ≈ A`),
`quad_vec` and `tanhsinh` (analytic antiderivatives). Cheap to write, but each
only *constrains* the answer rather than pinning it, so they must be paired with
a reference comparison to catch accuracy-for-speed trades.

### Expensive — statistical or high-precision (1 candidate)

Only `special.roots_hermite`, which needs quadrature exactness on polynomials up
to degree `2n-1`, node/weight symmetry, `sum(w) == sqrt(pi)` to high precision,
and ideally an mpmath cross-check.

**This distribution is the headline result of the screen.** The first snapshot
was dominated by samplers needing distributional verification; this one is 29/50
exactly verifiable and only 1/50 statistical. Expanding *outward* from
`_multivariate.py` makes verifiers dramatically cheaper, not more expensive.

## Rule-4 and rule-5 risk flags

These are the candidates whose qualification depends on a caveat. Read this
section before committing engineering time — each of these can silently waste a
week.

### Rule 4 — runtime dominated by a user callback

- **`integrate.quad_vec`** — qualifies **only** if the benchmark pins a cheap,
  array-broadcastable integrand. Worse: the loop being complained about is over
  the **fixed 15/21 Gauss-Kronrod node count**, which is a constant, not a
  growable dimension. The only real knob is adaptive-subdivision count ×
  output shape. Materially weaker than the scan's framing.
- **`stats.permutation_test`** — the harness must pin one cheap vectorized
  statistic. Additional unresolved question: the optimized version must consume
  the RNG stream identically to keep the fixed-seed `null_distribution`
  comparable, and it is not obvious that batching via `rng.permuted` can do
  that. **Confirm RNG-stream equivalence before building.**
- **`optimize.approx_fprime`** — `n+1` calls to the user's function *is* the
  runtime. See the spot-check note below; this one fails on three counts.
- Already excluded on this rule and worth remembering:
  `ndimage.labeled_comprehension`, `generic_filter*`, `geometric_transform`,
  `distance.cdist`/`pdist` with a callable metric, `stats.sobol_indices`,
  `stats.bootstrap`, `optimize.differential_evolution`.

### Rule 5 — non-default dispatch path required

Not disqualifying (these are all documented public kwargs), but the task PROMPT
and input grid must state them explicitly, and the reject rationale must not be
confused with the default path:

| Candidate | Required non-default invocation |
|---|---|
| `special.factorial` / `perm` / `stirling2` | `exact=True` (default `False` goes to a compiled ufunc) |
| `cluster.vq.kmeans2` | `minit='++'` (default `'random'`) |
| `interpolate.RegularGridInterpolator` | `method='cubic'`/`'quintic'`/`'pchip'` (default `'linear'`) |
| `signal.lfilter` | `len(a) == 1` (ordinary FIR usage) |
| `stats.mannwhitneyu` | `method='exact'` — `'auto'` picks exact **only** when `n1 ≤ 8` and `n2 ≤ 8` and there are no ties |
| `stats.cramervonmises_2samp` | `method='exact'` — `'auto'` picks exact **only** when both samples have ≤ 20 observations |
| `stats.ks_2samp` | `method='exact'` **and** `alternative` in `{'less','greater'}` **and** `n1 != n2` |
| `sparse.linalg.expm` | structurally upper-triangular input — but this is auto-detected at `_matfuncs.py:628`, so it is a natural input-grid choice, **not** an opt-in kwarg |

### Other caveats that gate a candidate

- **`SphericalVoronoi.calculate_areas` is only ~50–60 % addressable.** The
  scanner's own profiling at n = 128k–200k: ~40 % of the function is inside the
  compiled `_voronoi.sort_vertices_of_regions` (a real graph chase over triangle
  adjacency), ~34 % in `np.linalg.det`, ~20 % in Python glue. A rewrite cannot
  beat the compiled floor, so the ceiling is roughly **2×**. Either accept that
  bound explicitly or narrow the task to `calculate_solid_angles` alone.
- **`special.perm` is scalar-only.** Real asymptotic bignum headroom
  (sequential multiply vs binary-splitting product tree, where the same file
  already has `_range_prod`), but there is no array/batch dimension — one call
  with a large `N`, not a grid of shapes. It fits the batch-oriented harness
  poorly.
- **`stats.mannwhitneyu` has a warm-cache timing hazard.** `_MWU` stores
  `configurations` on a thread-local `_mwu_state`, and `set_shapes()` only
  invalidates when `(n1, n2)` *changes*. A timing loop that calls the reference
  repeatedly at fixed `(n1, n2)` measures a populated cache and the `O(maxu²)`
  loop never runs — the comparison then measures nothing. The harness must vary
  `(n1, n2)` per timed call or reset the thread-local. `page_trend_test` has the
  same shape of hazard via `self.all_pmfs` on `_pagel_state`.
- **`sparse.bsr_array.sum_duplicates` risks degenerating.** For CSR the ideal
  fix would be a one-line call to the compiled kernel — the exact reason the
  deprecated `spatial.distance_matrix` was rejected. It survives only because
  BSR block data is 3-D and cannot be handed to `csr_sum_duplicates` directly,
  forcing a real `lexsort`/`reduceat` rewrite. It is also an **in-place mutating
  method**, which fits the one-function `solution.py` contract badly.
- **`mstats.rankdata`'s scaling knob is tie density**, a property of the
  generated data rather than a shape parameter. An input grid that does not
  deliberately control the number of distinct values will just time the `O(n)`
  case.
- **`mstats.spearmanr` scales in column count**, which must reach the hundreds
  to matter, and each pair can carry a different active mask — correct
  vectorization is possible but fiddly, raising the risk of false verifier
  failures.
- **Near-duplicate pairs — build one, not both**: `{siegelslopes, theilslopes}`
  (shared `_robust_slopes`, shared dense `n×n` build);
  `{ShortTimeFFT.stft, ShortTimeFFT.istft}`; `{logm,
  fractional_matrix_power}` (shared `_sqrtm_triu` / `_inverse_squaring_helper`);
  `{pascal, invpascal, invhilbert}` (same comb-in-a-Python-loop family — two at
  most).
- **Class methods, not free functions**: `RegularGridInterpolator.__call__`,
  `ShortTimeFFT.stft`/`.istft`, `SphericalVoronoi.calculate_areas`,
  `bsr_array.sum_duplicates`, `dok_array.__add__`,
  `BarycentricInterpolator.__init__`, `KroghInterpolator.__init__`,
  `FloaterHormannInterpolator.__init__`. Each needs a thin wrapper to match the
  existing one-file, one-function contract. Worth generalizing the task
  scaffolding once rather than eight times.

## Spot-check results

At least twelve candidates were checked against the actual installed source.
Six carried a caveat that changes the disposition — which is the main argument
for doing this before building anything.

### Failed or materially weakened

1. **`scipy.optimize.approx_derivative` — the scan's top-ranked candidate,
   downgraded to Tier B / low.** Three independent problems:
   `hasattr(scipy.optimize, 'approx_derivative')` is **`False`** — it is not
   public API; only `approx_fprime` is, and only for `method='2-point'`. The
   per-column `np.copy` the scan calls an inefficiency is a **documented
   deliberate trade-off** (`_numdiff.py:696-701`: *"I also considered creating
   all the vectors at once, but that means assembling a very large N x N array.
   It's therefore a trade-off between N array copies or creating an NxN
   array."*) and the generator exists to support the `workers` parallel-map API.
   And it is rule-4 callback-dominated.
2. **`interpolate.KroghInterpolator` — Tier A → Tier B / low.** SciPy warns at
   `_polyint.py:333` that degrees above about thirty *"cause problems with
   numerical instability with 'KroghInterpolator'"*. `O(n²)` at `n = 30` is
   microseconds, and the trailing `r` dimension is vectorized NumPy, so there is
   no route to a multi-second window without triggering the warning. Textbook
   rule-1 failure.
3. **`stats.ks_2samp` — Tier A / high → Tier B / low.** The dispatch claim
   checks out exactly (reached only in the non-two-sided branch with
   `n1 != n2`, `_attempt_exact_2kssamp:7856`; two-sided uses the pythran
   `_compute_outer_prob_inside_method`). But the enclosing
   `np.errstate(invalid='raise', over='raise')` bails to `'asymp'` as soon as
   `special.binom(n1+n2, n1)` overflows float64 — around `n1+n2 ≈ 1030`. `lxj`
   is therefore capped near ~500 and the `O(lxj²)` loop cannot be calibrated to
   a multi-second window. `MAX_AUTO_N = 10000` is aspirational, not reachable.
4. **`stats.mannwhitneyu` — the "default `auto` also selects exact" claim is
   misleading.** `_mwu_choose_method` returns `'asymptotic'` whenever
   `n1 > 8 and n2 > 8` or any ties exist, so under the default the loop bound is
   at most `8·8/2 = 32`. Plus the warm-cache timing hazard described above.
5. **`stats.cramervonmises_2samp` — same shape of problem.** `'auto'` picks
   exact only when both samples have ≤ 20 observations (~441 loop iterations).
6. **`linalg.invhilbert`'s proposed verifier is unusable.** The scan suggests
   `np.allclose(hilbert(n) @ invhilbert(n), np.eye(n))`. Hilbert matrices are
   catastrophically ill-conditioned; this residual is meaningless beyond
   `n ≈ 13`. The verifier must use an exact integer / `object`-dtype reference.
7. **`interpolate.BarycentricInterpolator` has an unflagged RNG dependency.**
   The weights are computed against `rng.permutation(self.n)`
   (`_polyint.py:754`), so any exact-weight verifier must pin `rng=`. None of
   the reports mentioned this.

### Citation drift (correct evidence, imprecise line)

Most reports cite the **first line of their quoted evidence block** rather than
the public `def`, which is legitimate and checked out — `pascal:747`,
`invpascal:846`, `invhilbert:670` and `FloaterHormann:743` are all exactly the
start of the quoted code. The genuinely misleading ones are below. Corrected
`line` values are in the CSV.

| Cited | Actual |
|---|---|
| `cut_tree` at `_hierarchy_impl.py:1182` | 1182 is the helper `_order_cluster_tree`; the dominant `pre_order()` loop is at 1285, public `cut_tree` at 1211 |
| `expm_cond` at `_expm_frechet.py:304` | 304 is `expm_frechet_kronform` (loop at 347–353); public `expm_cond` at 357 |
| `make_smoothing_spline` at `_bsplines.py:2253` | 2253 is a `_compute_optimal_gcv_parameter` loop; public def at 2470 |
| `ShortTimeFFT.stft` at `_short_time_fft.py:1253` | 1253 is the loop inside `stft_detrend`, which `stft` delegates to; not in `stft` itself |
| `BarycentricInterpolator` at `_polyint.py:743` | 743 is `if wi is not None:`; the quoted weight loop is 16 lines later at 759–766 (`__init__` at 731) |
| public `def` lines, for reference | `pascal` 683 (loop 753), `invpascal` 769 (loop 855), `invhilbert` 606 (loop 671), `FloaterHormann._compute_weights` 743 (loop 747) |

### Confirmed exactly as claimed

`cluster.vq._kpp` (loop 556–567), `signal.lfilter` FIR fallback (2251),
`special.factorial` exact loop (2822–2838), `sparse._bsr.sum_duplicates`
(496–511), `RegularGridInterpolator._evaluate_spline` (565, including SciPy's
own *"difficult to vectorize this part entirely … requires explicit looping
over each point in xi"* comment), `_robust_slopes` dense build (638–640, shared
by `siegelslopes`/`theilslopes`), `mannwhitneyu` loop (126–136),
`ndimage.histogram` `_hist` + `do_map` (1613 / 563–566), and
`sparse.linalg.expm`'s automatic `structure = UPPER_TRIANGULAR if
_is_upper_triangular(A)` at `_matfuncs.py:628` — which upgrades that candidate
from "opt-in path" to "default path for triangular input".

No candidate carries a deprecation marker; every one of the 50 was confirmed
reachable as public API except `optimize.approx_derivative` (see above).

## Suggested next panel

If a second Laguna-style panel is wanted, this screen supports a five-task
deterministic panel with **zero** statistical verifiers, spanning five different
implementation patterns and three subpackages:

| Task | Pattern it exercises |
|---|---|
| `linalg.invpascal` | Scalar Python triple loop → recurrence; exact-integer oracle |
| `cluster.hierarchy.cut_tree` | Graph/tree algorithm rewrite; exact int-array oracle; measured `O(n²)` |
| `special.factorial(exact=True)` | Mask-scatter → argsort + segmented scan; stdlib oracle |
| `signal.lfilter` (FIR) | `apply_along_axis` → batched array op; two free oracles |
| `ndimage.histogram` | Per-label loop → single `bincount`; exact integer counts |

This deliberately omits the two RNG-stream-exact candidates
(`kmeans2`, `permutation_test`) until the harness question of reference-side RNG
and cache state (see the rule-5 flags) is settled.
