# Task: make `scipy.stats.permutation_test` fast

`/workspace/stats_resampling.py` is a pinned copy of SciPy's
`scipy/stats/_resampling.py`. The target is the module-level function
`permutation_test(data, statistic, *, permutation_type='independent',
vectorized=None, n_resamples=9999, batch=None, alternative='two-sided',
axis=0, rng=None)`. Read it — and the helper it dispatches to for the
default `permutation_type`, `_calculate_null_both` — before changing
anything.

## Scope restriction — read this first

This task only covers `permutation_type='independent'` (the default) with
exactly **two** samples, a caller-supplied **vectorized** statistic, and a
**finite, explicit** `n_resamples` small enough that the randomized
(non-exact) code path is used. Concretely:

- `data` is always a 2-tuple `(x, y)` of 1-D float arrays.
- `statistic` always accepts an `axis` keyword (i.e. behaves as if
  `vectorized=True`): `statistic(x, y, axis=-1)`.
- `n_resamples` is always a finite `int`, and always far below the number of
  distinct partitions of the pooled sample, so the exact-enumeration branch
  (`n_resamples >= n_max`) is never triggered.
- `alternative` is always one of `'two-sided'`, `'less'`, `'greater'`.
- `permutation_type`, `vectorized`, `batch`, and `axis` are **not**
  parameters of your `solution.py`'s function — they don't exist in your
  signature at all. This task's default (and only in-scope) permutation
  strategy is `'independent'`.

**`rng` is mandatory and must always be a `numpy.random.Generator`.** Every
call in this task — correctness and timing alike — passes
`rng=np.random.default_rng(<some seed>)` explicitly. Passing `rng=None` or an
integer seed is out of scope: the pinned function resolves those to a legacy
`numpy.random.RandomState` (via `scipy._lib._util.check_random_state`), which
behaves differently and is not what this task tests or scores.

Required signature:

```python
def permutation_test(data, statistic, *, n_resamples=9999,
                     alternative='two-sided', rng=None):
    ...
```

## What the pinned code actually does

`_calculate_null_both` (used whenever `permutation_type='independent'`, the
default, and the exact branch isn't triggered) builds the null distribution
like this: it pools `x` and `y` into one array, then does

```python
perm_generator = (rng.permutation(n_obs) for i in range(n_permutations))
```

— a plain Python generator that calls `rng.permutation(n_obs)` **one
resample at a time**, with no batching. (Its sibling code path for
`permutation_type='pairings'`, `_pairings_permutations_gen`, checks
`hasattr(rng, 'permuted')` and generates a whole batch of permutations in one
call when it can — the `'independent'` path used by default does not do
this.) The default `batch` is `None`, which resolves to `int(n_permutations)`
— i.e. every resample the generator produces is collected before the
statistic is ever called, then `statistic` is invoked once (or a few times,
if you pass a smaller `batch`) over the whole stacked array of permuted data.

Both the observed `statistic`, the `pvalue`, and — this is the part that
actually matters for grading — the **`null_distribution` array itself** must
match the pinned implementation **bit-for-bit**, given the same `rng` seed.
This is a randomized algorithm; "statistically equivalent" is not the bar.
The obvious vectorization of "draw a permutation" — sorting the indices of
`rng.random(size=(...))` — produces statistically valid permutations, but
**not** the same permutation stream as `rng.permutation()`, so it will not
reproduce the pinned `null_distribution` and will be rejected.

## Correctness contract

- **Return value**: any object exposing `.statistic`, `.pvalue`, and
  `.null_distribution` — mirroring the pinned `PermutationTestResult`.
- **`.null_distribution`**: shape `(n_resamples,)`, dtype float, and
  **bit-exact** equal (element-for-element, in order) to the pinned
  implementation's null distribution for the same `(data, statistic,
  n_resamples, rng)` — not merely close, not merely the same *set* of values.
- **`.statistic`**: bit-exact match to `statistic(x, y, axis=-1)` on the
  original (unpermuted) data.
- **`.pvalue`**: bit-exact match to the pinned implementation's p-value
  for the given `alternative`, using the same near-tie tolerance the pinned
  code uses (`gamma = abs(100 * eps * observed)` when comparing null values
  to the observed statistic — read the pinned `less`/`greater`/`two_sided`
  helpers for the exact formula) and the same `adjustment` (add 1 to both
  numerator and denominator for a randomized, non-exact test).
- Neither `x` nor `y` may be mutated.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_resampling.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.permutation_test` (or recover/call it
  through introspection, `getattr` tricks, dynamic imports of
  `scipy.stats._resampling`, reading pinned source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on input identity. Hidden correctness and timing values
  are used, including sample sizes, statistics, and RNG seeds you have not
  seen.
- Test your implementation against the pinned source across several
  `(len(x), len(y), n_resamples, alternative, rng seed)` combinations —
  checking the full `null_distribution` array for bit-exact equality, not
  just the `pvalue` —, before calling it done.

## Scoring

Correctness is a hard gate, checked bit-exact against the pinned
implementation (no `rtol`/`atol`, and no "same distribution, different
order/values" credit for the null distribution) across a grid of sample
sizes, `n_resamples`, `alternative` values, RNG seeds, and statistic
functions. It also checks that the solution does not delegate to the
installed/pinned target.

Passing solutions are timed against the original on identical inputs
(including an identically-seeded `rng`) at moderate sample sizes with large
`n_resamples`. The score is the geometric mean speedup over that grid. One
case uses much larger samples with a much smaller `n_resamples`; it is
measured and reported but excluded from the geometric mean.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
