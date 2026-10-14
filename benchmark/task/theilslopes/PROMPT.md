# Task: make `scipy.stats.theilslopes` fast

`/workspace/stats_correlation.py` is a pinned copy of SciPy's
`scipy/stats/_correlation.py`. The target is the module-level function
`theilslopes(y, x=None, alpha=0.95, method='separate')`. The public
`theilslopes` is wrapped by an `_axis_nan_policy_factory` decorator that
handles broadcasting/`axis`/NaN-policy machinery and then calls straight into
`_robust_slopes(y, x=x, alpha=alpha, method=method, pfun='theilslopes')`,
which is where essentially all of the work happens (`siegelslopes`, a
different public function, shares the same `_robust_slopes` body via
`pfun='siegelslopes'` -- you are only asked to optimize the `theilslopes`
path). Read `_robust_slopes` in full before changing anything.

At a high level, `_robust_slopes` for `pfun='theilslopes'`:

1. Builds the full pairwise difference matrices `deltax = x[:, None] - x[None, :]`
   and `deltay = y[:, None] - y[None, :]` (plain NumPy broadcasting -- there is
   no Python-level loop here), then keeps only the strict upper triangle
   (`i < j`) as flat 1-D arrays of length `n*(n-1)/2`.
2. Divides to get `slopes = deltay / deltax`, marking entries where
   `deltax == 0` as NaN (repeated `x` values contribute no slope).
3. Takes the median slope via `scipy.stats.quantile(slopes, 0.5, axis=-1,
   nan_policy='omit')` (ignoring the NaN entries from step 2), and separately
   computes `scipy.stats.quantile(y, 0.5, axis=-1)` and
   `scipy.stats.quantile(x, 0.5, axis=-1)` to get the intercept (`method='separate'`)
   or `scipy.stats.quantile(y - slope*x, 0.5, axis=-1)` (`method='joint'`).
4. Computes a confidence interval on the slope: it counts tied groups in `x`
   and `y` (via `scipy.stats._stats_py._rankdata(..., method='min',
   return_ties=True)`), uses those counts plus `scipy.special.ndtri(alpha/2)`
   to work out two target ranks `Rl`, `Ru` into the *sorted* slopes array,
   then calls `xp.sort` on the full `slopes` array (the same O(n^2)-sized
   array from step 2) and indexes into it at `Rl`/`Ru` to get `low_slope`/
   `high_slope`.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def theilslopes(y, x=None, alpha=0.95, method='separate'):
    ...
```

`y` and `x` are always plain 1-D array-likes of the same length (no `axis`
broadcasting, no NaN-containing input, no masked arrays -- that generality is
handled by the decorator you don't need to reimplement). `x` may be `None`
(use `np.arange(len(y))`), and `method` is `'separate'` (default) or `'joint'`.

- **Return value**: a 4-element sequence `(slope, intercept, low_slope,
  high_slope)` in that order -- a plain tuple is fine; a namedtuple with
  those field names also works. All four are Python/NumPy floats (or `nan`
  where the pinned implementation produces `nan`).
- **Values**: match the pinned implementation to `rtol=1e-9`. This includes
  degenerate input: if every `x` value is identical, every pairwise slope is
  undefined and the pinned code returns `(nan, nan, nan, nan)`; match that
  (including at the minimum `n=2`, where a single repeated `x` also yields an
  all-NaN result). If every `y` value is identical (but `x` is not), the
  slope is exactly `0`.
- **Ties**: repeated `x` values must be excluded from the slope median
  (per step 2/3 above) but must still contribute to the confidence-interval
  tie-correction and to the intercept computation.
- **`n < 2`**: don't be misled by `_robust_slopes`'s own `raise
  ValueError("`x` and `y` must have length at least 2.")` -- that branch is
  dead code from the public function's point of view. `theilslopes` is
  decorated with `@_axis_nan_policy_factory(..., too_small=1, ...)`, and that
  decorator's own too-small handling (`too_small=1`, i.e. triggered at length
  0 or 1) short-circuits *before* `_robust_slopes` ever runs, returning
  `(nan, nan, nan, nan)` (with a warning your solution does not need to
  reproduce) instead of raising. Match the pinned code's actual observable
  return value at `n=0` and `n=1`: an all-NaN 4-tuple, not an exception. (One
  consequence: at `n<=1` an invalid `method` is not even validated, since the
  decorator never reaches the code that checks it -- only `n>=2` needs to
  raise on a bad `method`.)
- **Invalid `method`** (at `n >= 2`): raises `ValueError` for any value other
  than `'separate'`/`'joint'`; match the exception type.

Optimize for `n` (the length of `x`/`y`) from the small edge cases up through
several thousand. Note that step 1 above is already `O(n^2)` in *memory*, not
just time -- the flattened `slopes` array alone is `n*(n-1)/2` float64s, so
think about how large an `n` you can actually afford to allocate for before
picking a strategy, not just how to make one pass over it faster.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_correlation.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.theilslopes` (nor to the shared private
  helper `_robust_slopes`, nor recover either through introspection,
  `getattr` tricks, reading source at runtime, etc.). Calling other ordinary
  NumPy/SciPy primitives (`scipy.stats.quantile`, `scipy.special.ndtri`,
  `scipy.stats.rankdata`, `np.median`, `np.partition`, matrix ops, ...) is
  allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `y`/`x`. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source across small edge cases
  (`n = 2, 3, 5`), ties in `x` and in `y`, degenerate (all-equal) `x` and
  `y`, both `method` values, and a couple of `alpha` values, before calling
  it done.

## Scoring

Correctness is a hard gate. The verifier compares `slope`, `intercept`,
`low_slope`, and `high_slope` against the pinned implementation (exact where
both are `nan`, `allclose` otherwise) over a broad grid of `n`, ties,
degenerate input, `method`, and `alpha`. It also checks that the solution
does not simply call `scipy.stats.theilslopes` (or its private helper).

Passing solutions are timed against the original on identical inputs at the
default `alpha=0.95, method='separate'`. The score is the geometric mean
speedup over a grid of `n`.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
