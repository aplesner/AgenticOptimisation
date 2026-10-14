# Task: make `scipy.stats.boxcox_normmax` fast

`/workspace/stats_morestats.py` is a pinned copy of SciPy's
`scipy/stats/_morestats.py`. The target is the module-level function

```python
def boxcox_normmax(
    x, brack=None, method='pearsonr', optimizer=None, *, ymax=_BigFloat_singleton,
    nan_policy='propagate'
):
    ...
```

Read it (and the `boxcox`, `boxcox_llf`, `_calc_uniform_order_statistic_medians`,
and `_boxcox_inv_lmbda` functions it calls) before changing anything.

## What the pinned code does

`boxcox_normmax` finds the Box-Cox transform parameter `lmbda` that best
normalizes `x`, by minimizing an objective function with
`scipy.optimize.brent` (the default, when `optimizer` is not given) or with a
caller-supplied `optimizer` callable. There are two objective functions,
selected by `method`:

- `method='pearsonr'` (the default): the objective builds the fixed
  (lambda-independent) normal order-statistic medians `xvals` once, then for
  every trial `lmbda` during the bracket search it calls `boxcox(x, lmbda)`
  (this in turn calls `scipy.special.boxcox`), sorts the result with
  `np.sort`, and computes `scipy.stats.pearsonr` between the sorted transform
  and `xvals`. Brent's downhill bracket search evaluates this objective
  roughly 10-20 times before the returned `lmbda` is considered converged, and
  each evaluation repeats the transform-and-sort from scratch.
- `method='mle'`: the objective is `-boxcox_llf(lmbda, x)`, evaluated the
  same way under `scipy.optimize.brent`.
- `method='all'`: runs both and returns a length-2 array `[pearsonr_result,
  mle_result]`.

After the optimizer converges, unless `ymax` is (or resolves to) `inf`, the
result is clamped so that `|boxcox(x_extreme, lmbda)| <= ymax` (using
`_boxcox_inv_lmbda`, which calls `scipy.special.lambertw`), where
`x_extreme` is whichever of `x.max()`/`x.min()` produces the larger-magnitude
transform. Note this clamp step runs for **every** `method`, including
`'pearsonr'` — the docstring's claim that `ymax` is "ignored when
method='pearsonr'" does not match the code.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def boxcox_normmax(x, brack=None, method='pearsonr', optimizer=None, *,
                    ymax=None, nan_policy='propagate'):
    ...
```

The pinned function's real default for `ymax` is a private sentinel object
(`_BigFloat_singleton`) that your self-contained `solution.py` cannot import.
Use `ymax=None` to mean "not supplied": when the caller does not pass `ymax`
(i.e. it is `None`), behave exactly like the pinned default — compute
`ymax = np.finfo(dtype).max / 10000` where `dtype` is `x`'s floating dtype (or
`float64` if `x` is not already floating). When the caller passes an explicit
`ymax` (a positive float, or `float('inf')` for the unconstrained result),
use it directly; raise `ValueError` if it is `<= 0`.

## Correctness contract

- **`x`**: 1-D array-like of positive, finite reals (`x >= 0`, matching the
  code's actual check — not the docstring's stronger "must contain only
  positive... numbers" wording). If any entry is negative or non-finite
  (after `nan_policy` handling), raise the same `ValueError` the pinned code
  raises.
- **`method`**: `'pearsonr'` (default), `'mle'`, or `'all'`; any other value
  raises `ValueError`. For `'all'`, the return value is a length-2
  `float64` array `[pearsonr_result, mle_result]`; for the other two methods
  it is a scalar float.
- **`brack`**: a 2-tuple starting bracket for the internal `optimize.brent`
  call when `optimizer` is not given (pinned default `(-2.0, 2.0)`). If
  `optimizer` is given, `brack` must be `None` — raise `ValueError` if both
  are given.
- **`optimizer`**: a callable taking one argument (the objective function,
  already closed over the data) and returning an object with an `x`
  attribute holding the optimum (e.g. what `scipy.optimize.minimize_scalar`
  returns). Raise `ValueError` if it is given but not callable, or if it
  returns something with no usable `x` attribute.
- **`nan_policy`**: `'propagate'` (any NaN in `x` makes the result NaN,
  without erroring), `'omit'` (NaNs are dropped from `x` before computing),
  or `'raise'` (a `ValueError` if `x` contains NaN). Match the pinned code's
  exception type for `'raise'`.
- **Tolerance**: the verifier compares your returned `lmbda` (or, for
  `method='all'`, each element) against the pinned implementation's to a
  tight absolute+relative tolerance, calibrated from repeated measurements of
  a faithful reimplementation against the pinned code across many sample
  sizes and seeds. Converging to a visibly looser tolerance than the pinned
  Brent search does **will** be caught — do not shortcut the optimizer's
  convergence criterion to save iterations.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_morestats.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.boxcox_normmax` (or recover/call that
  target through introspection, `getattr` tricks, dynamic imports of
  `scipy.stats._morestats`, reading its source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — including `scipy.stats.boxcox`,
  `scipy.special.boxcox`, `scipy.stats.boxcox_llf`, `scipy.stats.pearsonr`,
  `scipy.optimize.brent`/`minimize_scalar`, `scipy.special.lambertw`, sorting,
  vectorized NumPy ops, ... — is allowed and expected.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity/hash of `x`. Hidden correctness and
  timing inputs are used.
- Check your implementation against the pinned source across small edge
  cases, all three `method` values, both `nan_policy` branches, and an
  explicit `ymax`, before calling it done.

## Scoring

Correctness is a hard gate: value tolerance (as above), dtype/shape (for
`method='all'`), and exception behavior are all checked against the pinned
implementation over a broad grid of `x`, `method`, `brack`, `optimizer`,
`ymax`, and `nan_policy`. The verifier also checks that the solution does not
call `scipy.stats.boxcox_normmax`.

Passing solutions are timed against the original on identical inputs at the
default `method='pearsonr'`, over a grid of sample sizes `x` realistically
ranges over (roughly 1e3 to 1e6 elements). The score is the geometric mean
speedup over that grid. One additional case using `method='mle'` is measured
and reported but excluded from the score.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
