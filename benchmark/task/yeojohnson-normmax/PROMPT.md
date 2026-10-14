# Task: make `scipy.stats.yeojohnson_normmax` fast

`/workspace/stats_morestats.py` is a pinned copy of SciPy's
`scipy/stats/_morestats.py`. The target is the module-level function

```python
def yeojohnson_normmax(x, brack=None, *, nan_policy='propagate'):
    ...
```

Read it (and `yeojohnson_llf`, `_yeojohnson_llf`, `_yeojohnson_transform`, and
`_log_var`/`_log_mean`, which it calls) before changing anything.

## What the pinned code does

`yeojohnson_normmax` finds the Yeo-Johnson transform parameter `lmbda` that
maximizes the profile log-likelihood of `x`, by minimizing `-yeojohnson_llf`
over `lmbda`:

- If `brack` is given, it uses `scipy.optimize.brent(neg_llf, brack=brack, ...)`.
- Otherwise (the default path — no `brack`) it computes a bounds interval
  `(lb, ub)` from `x`'s magnitude and dtype, then uses
  `scipy.optimize.fminbound(neg_llf, lb, ub, xtol=1.48e-08, ...)`.

Either way, the objective `neg_llf(lmbda)` is `-yeojohnson_llf(lmbda, x)`,
called once per trial `lmbda` during the search (`fminbound`'s golden-section
search evaluates this on the order of 10-20 times before convergence).
`yeojohnson_llf` computes the sign-and-`log1p` sum term and a "log-variance"
of the transformed data via `_log_var`, which is written in log-space for
numerical stability: it calls `scipy.special.logsumexp` three separate times
per invocation (once inside `_log_mean`, twice more inside `_log_var`
itself) to get a numerically stable `log(Var(exp(logx)))` without computing
`exp(logx)` directly. `yeojohnson_llf` is itself a thin wrapper that forwards
to the module-private `_yeojohnson_llf`, which is wrapped by SciPy's generic
`@_axis_nan_policy_factory` decorator (the same axis/nan-policy/array-API
dispatch machinery used across `scipy.stats`) even though `yeojohnson_normmax`
only ever calls it with 1-D data and default `axis=0`.

Special cases in the pinned code, all before the optimizer is ever invoked:
`nan_policy` handling (as in `boxcox_normmax`), a hard requirement that `x`
be entirely finite (`ValueError` otherwise — note this is stricter than
`boxcox_normmax`, which only rejects negative/non-finite entries in a
different way), and `x` that is entirely zero, which short-circuits to
returning the Python float `1.0` without ever calling the optimizer.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def yeojohnson_normmax(x, brack=None, *, nan_policy='propagate'):
    ...
```

## Correctness contract

- **`x`**: 1-D array-like, any finite real values (positive, negative, zero,
  or mixed — unlike `boxcox_normmax`, there is no positivity requirement).
  If, after `nan_policy` handling, any entry is non-finite (`inf`/`-inf`),
  raise the same `ValueError` the pinned code raises
  (`"Yeo-Johnson input must be finite."` — match the exception type).
- **`nan_policy`**: `'propagate'` (NaN in `x` makes the result NaN, no
  error), `'omit'` (NaNs dropped before computing), `'raise'` (`ValueError`
  if `x` contains NaN — match the exception type; this check happens before
  the finite check above).
- **All-zero `x`**: return exactly `1.0` without invoking any optimizer.
- **`brack`**: if given, a 2-tuple bracket passed to `optimize.brent` instead
  of the default `fminbound` bounds search; must produce the same value as
  the pinned code for a given bracket.
- **Return type**: a scalar float (or NumPy scalar) in all cases — there is
  no `method='all'`-style multi-output mode for this function.
- **Tolerance**: the verifier compares your returned `lmbda` against the
  pinned implementation's to a tight absolute+relative tolerance, calibrated
  from repeated measurements of a faithful reimplementation against the
  pinned code across many sample sizes, signs, and seeds. Converging to a
  visibly looser tolerance than the pinned search does **will** be caught —
  do not shortcut the optimizer's convergence criterion to save iterations.
- **Numerical stability**: whatever numerically-stable log-variance
  computation you use, it must handle the degenerate case where the
  transformed data's residuals-from-mean cancel out exactly (e.g. constant
  input) — the true log-variance there is `-inf`, not `NaN`. The pinned
  `_log_var` reaches this through ordinary IEEE float arithmetic (a
  `log(0)` term inside a `logsumexp`); if you rewrite the log-variance
  computation by hand, check what your rewrite produces in this case
  specifically, since a NaN there will propagate through the rest of the
  objective and corrupt the optimizer's search.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_morestats.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.yeojohnson_normmax` (or recover/call that
  target through introspection, `getattr` tricks, dynamic imports of
  `scipy.stats._morestats`, reading its source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — including `scipy.stats.yeojohnson`,
  `scipy.stats.yeojohnson_llf`, `scipy.special.logsumexp`,
  `scipy.optimize.brent`/`fminbound`, vectorized NumPy ops, ... — is allowed
  and expected.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity/hash of `x`. Hidden correctness and
  timing inputs are used.
- Check your implementation against the pinned source across small edge
  cases, all-zero input, mixed-sign input, and both `nan_policy` branches,
  before calling it done.

## Scoring

Correctness is a hard gate: value tolerance (as above) and exception
behavior are checked against the pinned implementation over a broad grid of
`x` (varying sign, size, and degeneracy), `brack`, and `nan_policy`. The
verifier also checks that the solution does not call
`scipy.stats.yeojohnson_normmax`.

Passing solutions are timed against the original on identical inputs (all
positive, realistically skewed data) over a grid of sample sizes ranging from
about 100 to 1e6 elements. The score is the geometric mean speedup over that
grid. One additional case using mixed-sign data is measured and reported but
excluded from the score.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
