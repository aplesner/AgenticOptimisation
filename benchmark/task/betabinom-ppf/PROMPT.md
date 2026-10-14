# Task: make `scipy.stats.betabinom.ppf` fast

`/workspace/stats_discrete_distns.py` is a pinned copy of SciPy's
`scipy/stats/_discrete_distns.py`. The target is
`betabinom_gen.ppf(self, q, n, a, b)`, i.e. `scipy.stats.betabinom.ppf`. Find
`class betabinom_gen(rv_discrete)` and read it -- it defines `_argcheck`,
`_get_support`, `_logpmf`/`_pmf`, and `_stats`, but it does **not** define
`_ppf` or `_cdf`.

`/workspace/stats_distn_infrastructure.py` is a pinned copy of SciPy's
`scipy/stats/_distn_infrastructure.py`. It is included so you can read the
generic machinery `betabinom` inherits (you are not asked to modify it, and
your solution must not import it or the pinned discrete-distributions file --
see Rules). Since `betabinom_gen` has no `_ppf`/`_cdf` override, calling
`betabinom.ppf(q, n, a, b)` runs, per element of `q`:

1. `rv_discrete.ppf` (around `def ppf(self, q, *args, **kwds)`) handles the
   `q<=0`/`q>=1`/invalid-parameter edge cases, then calls the generic
   `self._ppf(*goodargs)` for everything else.
2. `betabinom` doesn't override `_ppf`, so this resolves to `rv_generic`'s
   generic inverse: `self._ppfvec`, built by wrapping the module-level
   `_drv2_ppfsingle` in `np.vectorize` -- i.e. a **plain Python loop over the
   array of `q` values**, one independent basic-bisection search per element.
3. Each bisection step calls `self._cdf(c, *args)` at some candidate integer
   `c`, which (`rv_discrete._cdf`) forwards to `self._cdfvec`, itself
   `np.vectorize(self._cdf_single)` -- another per-element Python dispatch.
4. `_cdf_single(k, n, a, b)` (around `def _cdf_single(self, k, *args)`) computes
   `np.sum(self._pmf(np.arange(0, k+1), n, a, b))` -- i.e. it **resums the pmf
   from scratch over the full range `[0, k]`** every single time it's called.
   `betabinom._logpmf` (in the pinned discrete-distributions file) is a
   closed-form `betaln`-based formula, O(1) per point, but `_cdf_single`
   evaluates it at `O(k)` points and re-does this for every bisection step of
   every query.

So a single `ppf(q_array, n, a, b)` call does, roughly,
`len(q_array) * log2(n)` bisection steps, and each step resums the pmf over a
range that can be as large as `n`. Profiling the pinned code on a
realistic-size call shows over 90% of wall time inside `_logpmf`, called
there over and over on overlapping ranges that were already summed for a
previous bisection step or a previous query.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def ppf(q, n, a, b):
    ...
```

It must behave like `scipy.stats.betabinom.ppf(q, n, a, b)` from the pinned
source (no `loc` -- fixed at its default 0, no need to support overriding it):

- **Broadcasting**: `q`, `n`, `a`, `b` broadcast together exactly like
  NumPy/scipy (scalar-scalar-scalar-scalar -> scalar-shaped `()` output; any
  array combination -> the broadcast shape).
- **dtype**: always `float64` -- yes, even though every valid output value is
  mathematically an integer. This matches the pinned/installed scipy
  behavior exactly (`rv_discrete.ppf` always returns a float64-dtype array,
  never an integer dtype).
- **Correctness tolerance**: despite the float64 dtype, values must match the
  pinned implementation **exactly** (checked with `==`/`np.array_equal`
  semantics, not `allclose`) wherever both are finite -- these are exact
  integers stored as floats, at magnitudes far below where float64 loses
  integer precision, so there is no legitimate floating-point excuse for a
  mismatch. `nan`/`inf` placement must also match exactly.
- **`q` domain**: `q < 0` or `q > 1` -> `nan`. `q == 0` -> `-1` (i.e. `a-1`
  where `a=0` is the left edge of the support). `q == 1` -> `n` (the right
  edge of the support).
- **Parameter validity** (`_argcheck`): valid inputs need `n >= 0`, `n`
  integral (`n == floor(n)`), `a > 0`, `b > 0`. Outside that, per-element,
  the result is `nan` -- matching scipy's `_argcheck` failure behavior, not
  an exception.
- `n`, `a`, `b` may each be scalars or arrays (broadcasting with `q` and each
  other); when they're arrays, different elements of the output may
  correspond to different `n`/`a`/`b`.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_discrete_distns.py`,
  `/workspace/stats_distn_infrastructure.py`, or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.betabinom` (its `ppf`, `cdf`, `pmf`, `sf`,
  `isf`, or constructing a fresh instance of `betabinom_gen`), and do not
  recover it through introspection, `getattr` tricks, reading its source at
  runtime, etc. Calling other ordinary NumPy/SciPy primitives
  (`scipy.special.betaln`, `np.cumsum`, `np.searchsorted`, ...) is allowed
  and is how you'd port the pmf formula yourself -- it's given in closed form
  in the pinned file's docstring and `_logpmf` method.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `q`/`n`/`a`/`b`. Hidden correctness
  and timing values are used.
- Check your implementation against the pinned source across the edge cases,
  several `(n, a, b)` combinations, and a range of `q`, before calling it
  done.

## Scoring

Correctness is a hard gate, checked as described above (exact match on
finite values, exact `nan`/`inf` placement) over a grid of `(n, a, b)` and
`q`, plus edge cases (invalid `n`/`a`/`b`, `q` at/outside `[0, 1]`,
non-integral `n`). It also checks that the solution does not simply call
`scipy.stats.betabinom`.

Passing solutions are timed against the pinned original on identical inputs:
each timed case calls `ppf` once on an array of `m` query points for a fixed
`(n, a, b)`, with `n` (the number of trials, i.e. the support size) growing
across cases from the low thousands into the tens of thousands -- a
realistic range for beta-binomial models of count data (e.g. impression- or
sample-level trial counts). The score is the geometric mean speedup over the
cases marked scored; a single-query-point case is measured and reported but
excluded from the score.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
