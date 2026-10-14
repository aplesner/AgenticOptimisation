# Task: make `scipy.integrate.quad_vec` fast

`/workspace/integrate_quad_vec.py` is a pinned copy of SciPy's
`scipy/integrate/_quad_vec.py`. The target is the module-level function
`quad_vec`. Read it in full before changing anything, in particular
`_quadrature_gk` (called by `_quadrature_gk21`/`_quadrature_gk15`) and the
adaptive subdivision loop inside `quad_vec` itself (`heapq`, `LRUDict`,
`MapWrapper`, `_subdivide_interval`).

## The mechanism

`quad_vec` adaptively integrates a vector-valued function `f` over `[a, b]`
by maintaining a heap of subintervals, always splitting the ones with the
largest estimated error, until the total error estimate is below
`max(epsabs, epsrel * norm(integral))` or `limit` subintervals are reached.
For each subinterval it evaluates one Gauss-Kronrod rule (`_quadrature_gk21`
by default on a finite interval):

```python
for i in range(len(x)):
    ff = f(c + h*x[i])
    fv[i] = ff
    s_k += vv * ff
    s_k_abs += vv * abs(ff)
for i in range(len(w)):
    s_g += w[i] * fv[2*i + 1]
```

— a plain Python `for` loop over the 21 fixed abscissas, calling `f` once
per point (exactly as documented: `f` is always called with a single scalar
`x`, never a batch), and accumulating several running sums
(`s_k`, `s_g`, `s_k_abs`, `s_k_dabs`) with ordinary Python arithmetic. Around
that, the outer adaptive loop does its own per-iteration bookkeeping: a
`heapq`-based priority queue of pending intervals, an `LRUDict` cache of
already-computed subinterval integrals (`interval_cache`), a `MapWrapper`
context manager entered fresh on every pass through the `while` loop, and
(only when `full_output=True`) a `_Bunch` result object built from the
accumulated interval/integral/error arrays. None of this per-call,
per-subdivision Python bookkeeping depends on the *dimension* of `f`'s
output — it is paid once per quadrature evaluation and once per
subdivision regardless of whether `f(x)` returns a scalar or a
1000-element vector.

**This matters for how you should read the benchmark grid**: as the output
dimension grows, the genuine floating-point work happening *inside* `f`
itself (and inside whatever vectorized array math you use to replace the
Python bookkeeping) grows too, so the fixed per-call overhead becomes a
shrinking fraction of the total. Do not be surprised if your measured
speedup is highest at small output dimensions and shrinks — but does not
vanish — as the dimension grows; that shrinkage is real and expected, not a
sign your solution is broken.

## Adaptivity — read this before optimizing

`quad_vec` is **adaptive**: the number of subintervals it ends up using
depends on `f`, the integration bounds, and the tolerances. A solution that
returns a value within tolerance by converging *more loosely* than the
pinned algorithm is not a faster implementation of the same algorithm — it
is doing less work and arriving at a coincidentally-close answer. The
verifier checks this directly: it calls both implementations with
`full_output=True` on the same pinned integrand/bounds/tolerance and
requires your solution's `info.neval` to be at least 90% of the pinned
original's `info.neval` on that exact case, in addition to checking the
returned integral value to tight tolerance. Matching the original's
subdivision *behavior*, not just its final answer, is part of the
correctness contract.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def quad_vec(f, a, b, epsabs=1e-200, epsrel=1e-8, norm='2', full_output=False):
    ...
```

**Scope**: the pinned function also accepts `cache_size`, `limit`,
`workers`, `points`, `quadrature`, and `args` keyword arguments, and supports
infinite/semi-infinite bounds. **None of those are exercised by the
verifier** — it never passes them, `a` and `b` are always finite, and the
default `quadrature=None` (Gauss-Kronrod 21-point, i.e. `_quadrature_gk21`)
is always what the pinned code would select for a finite interval. You do
not need to implement or accept any of them.

It must behave like `scipy.integrate.quad_vec(f, a, b, epsabs=epsabs,
epsrel=epsrel, norm=norm, full_output=full_output)` from the pinned source,
for finite `a`, `b` (which may be in either order — `b < a` is not special-
cased by the pinned code, it simply flows through the arithmetic) and `f`
called with a single scalar `x`, returning either a plain Python
`float`/`complex` or a fixed-shape NumPy array on every call (the shape does
not vary call-to-call, matching every realistic use):

- **Returns** `(res, err)` by default, or `(res, err, info)` when
  `full_output=True`, matching the pinned `res`/`err`/`info` semantics
  exactly, including the scalar-vs-array specialization: if `f` returns a
  plain Python `float`/`complex`, `res` must also be a plain
  `float`/`complex` (not a 0-d or 1-element array); if `f` returns an
  ndarray, `res` is an ndarray of that same shape.
- **`info`** (when requested) exposes `neval`, `success`, `status`,
  `message`, `intervals` (shape `(num_intervals, 2)`), `integrals`, and
  `errors`, with the same meaning as the pinned `_Bunch`.
- **`norm`**: `'2'` (default, `np.linalg.norm`) and `'max'` (max-abs) must
  both be supported and must select the same error norm the pinned code
  uses.
- Tolerances: `tol = max(epsabs, epsrel * norm(current_integral_estimate))`
  is checked against the running error estimate to decide when to stop
  subdividing — an looser `epsrel`/tighter `epsabs` changes how many
  subdivisions happen, and your implementation must make the same tradeoff
  (see "Adaptivity" above).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/integrate_quad_vec.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.integrate.quad_vec` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives is allowed.
- Do not call `f` with a batched/vectorized `x` (an array of multiple
  abscissas at once) — the pinned contract, and every correctness/timing
  case, calls `f` with one scalar `x` at a time, and a hidden `f` is not
  guaranteed to accept anything else.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache results keyed on the identity of `f`, `a`, `b`, or the tolerances.
  Hidden correctness and timing cases are used.
- Test your implementation against the pinned source across small and large
  output dimensions, both norms, tight and loose tolerances, and
  `full_output=True`, checking both the returned value and `info.neval`,
  before calling it done.

## Scoring

Correctness is a hard gate: the verifier compares the returned value(s) to
tight tolerance, checks the scalar/array return-type distinction, checks
`info` fields when `full_output=True`, and — critically — checks that
`info.neval` on each scored timing configuration is not substantially lower
than the pinned original's, so a looser-converging "optimization" is
rejected rather than rewarded. It also checks that the solution does not
simply call `scipy.integrate.quad_vec`.

Passing solutions are timed against the original on a pinned family of
vector-valued integrands (the docstring's own `f = lambda x: x**alpha`
pattern, with `alpha` ranging from a single value up to a 1000-element
vector — a realistic span for evaluating an integral across many parameter
values or basis functions at once) at fixed, pinned tolerances. One case
uses an artificially expensive `f` to show that the available speedup
shrinks toward nothing once the per-call cost of `f` itself dominates the
framework overhead being optimized; that case is not scored. The score is
the geometric mean speedup over the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
