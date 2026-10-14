# Task: make `scipy.stats.norminvgauss.ppf` fast

`/workspace/stats_continuous_distns.py` is a pinned copy of SciPy's
`scipy/stats/_continuous_distns.py`. The target is
`norminvgauss_gen.ppf(self, q, a, b)`, i.e. `scipy.stats.norminvgauss.ppf`.
Find `class norminvgauss_gen(rv_continuous)` in the pinned file and read it.

The class does **not** define `_ppf`. `ppf` is inherited unchanged from the
generic `rv_continuous` machinery (in `scipy/stats/_distn_infrastructure.py`,
not included here — you don't need to modify it, only to understand what it
does): for a scalar `(q, a, b)` it brackets and then calls
`scipy.optimize.brentq` on `self.cdf(x, a, b) - q`, and `self.cdf` dispatches
to `_cdf`, which *is* defined here:

```python
def _cdf(self, x, a, b):
    return _norminvgauss_quadrature(-np.inf, x, a, b)
```

`_norminvgauss_quadrature` (module-level, just above the class) is a
`@np.vectorize`-wrapped scalar function that calls `scipy.integrate.quad` on
`norminvgauss._pdf` once per `(x, a, b)` triple. So a single `ppf` call on an
array of `q` values does, per element: brentq bisection, and *each*
bisection step re-runs `integrate.quad` (its own adaptive refinement,
re-evaluating the pdf from scratch) through the full public `.cdf()`
dispatch machinery (broadcasting, argument validation, etc.) on top.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def ppf(q, a, b):
    ...
```

It must behave like `scipy.stats.norminvgauss.ppf(q, a, b)` from the pinned
source (no `loc`/`scale` — they are fixed at their defaults 0 and 1 and you
do not need to support overriding them):

- **Broadcasting**: `q`, `a`, `b` broadcast together exactly like NumPy/scipy
  (scalar-scalar-scalar -> scalar-shaped `()` output; any array combination
  -> the broadcast shape). dtype is always `float64`.
- **Domain**: valid parameters are `a > 0` and `|b| < a`. Outside that,
  return `nan` (matching scipy's `_argcheck` failure behavior) — elementwise,
  if `a`/`b` are arrays with some valid and some invalid entries.
- **`q` edges**: `q < 0` or `q > 1` -> `nan`. `q == 0` -> `-inf`. `q == 1` ->
  `+inf`.
- **Tolerance**: this is a genuinely numerical target, not an exact-integer
  one. Correctness is checked with `rtol=1e-3, atol=1e-3` against the pinned
  implementation's value (nan/inf placement must match exactly; finite
  values need only agree to that tolerance). The query grid used for scoring
  stays inside `q in [0.03, 0.97]`, and shape parameters stay away from the
  `|b|/a -> 1` boundary — realistic modeling ranges (e.g. quantile bands on a
  fitted return distribution), not distributional extremes.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_continuous_distns.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.stats.norminvgauss` (its `ppf`, `cdf`, `pdf`,
  `sf`, `isf`, or constructing a fresh instance of `norminvgauss_gen`), and
  do not recover it through introspection, `getattr` tricks, reading its
  source at runtime, etc. Calling other ordinary NumPy/SciPy primitives
  (`scipy.special.k1e`, `scipy.integrate.*`, `scipy.optimize.brentq`, FFTs,
  linear algebra, ...) is allowed and is how you'd port the pdf formula
  yourself — the docstring in the pinned file gives it in closed form.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `q`/`a`/`b`. Hidden correctness and
  timing values are used.
- Check your implementation against the pinned source across the edge cases,
  several `(a, b)` combinations, and a range of `q`, before calling it done.

## Scoring

Correctness is a hard gate, checked as described above over a grid of
`(a, b)` and `q`, plus the edge cases (invalid `a`/`b`, `q` at/outside
`[0, 1]`). It also checks that the solution does not simply call
`scipy.stats.norminvgauss`.

Passing solutions are timed against the pinned original on identical inputs:
each timed case calls `ppf` once on an array of `n` query points for a fixed
`(a, b)`, and `n` grows across cases from a single-point lookup up into the
high hundreds. The score is the geometric mean speedup over the cases marked
scored (the single-point case is measured and reported but excluded from the
score).

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
