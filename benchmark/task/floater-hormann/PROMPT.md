# Task: make `scipy.interpolate.FloaterHormannInterpolator`'s construction fast

`/workspace/interpolate_bary_rational.py` is a pinned copy of SciPy's
`scipy/interpolate/_bary_rational.py`. The target is the weight-computation
step of `FloaterHormannInterpolator(points, values, d=3)` construction --
i.e. `FloaterHormannInterpolator._compute_weights`, which the base class
`_BarycentricRational.__init__` calls once per construction. Read
`_BarycentricRational.__init__`, `_BarycentricRational._input_validation`,
`FloaterHormannInterpolator._input_validation`, and
`FloaterHormannInterpolator._compute_weights` before changing anything.

**This task is about construction, not evaluation.** `_BarycentricRational.__call__`
(the code that evaluates the interpolant at query points once it's built) is
already a fully vectorized NumPy Cauchy-matrix computation and is not part of
what you're asked to speed up or what gets timed.

The weights depend only on the x-coordinates (`points`) and `d`, not on the
y-values (`values`) -- `_compute_weights(self, z, f, d)` never reads `f`
except to pass it through unchanged in its return tuple. `_compute_weights`
itself is:

```python
def _compute_weights(self, z, f, d):
    w = np.zeros_like(z, dtype=np.result_type(z, 1.0))
    n = w.size
    for k in range(n):
        for i in range(max(k-d, 0), min(k+1, n-d)):
            w[k] += 1/np.prod(np.abs(np.delete(z[k] - z[i : i + d + 1], k - i)))
    w *= (-1.)**(np.arange(n) - d)
    return z, f, w
```

For each of the `n` output indices `k`, the inner loop ranges over at most
`d+1` window-start positions `i`; for each one it slices a window of `d+1`
points out of `z`, computes an elementwise absolute difference against
`z[k]`, deletes the self-term (`np.delete`, which reallocates), takes the
product of what's left, and accumulates `1/that`. `d` defaults to 3, so the
inner work per `(k, i)` pair touches at most 4 numbers -- this is `O(n * d^2)`
total floating-point work, which for the default `d` is tiny. Almost all of
the wall-clock cost is Python-level and NumPy-call-level overhead: `n`
iterations of the outer loop, each running a handful of tiny NumPy calls
(slicing, subtraction, `np.delete`, `np.prod`) whose actual arithmetic never
exceeds a few elements.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def floater_hormann_weights(x, d=3):
    ...
```

It must behave like the weight-computation step of
`FloaterHormannInterpolator(x, y, d=d)` for **any** `y` of matching length
(again: the weights don't depend on `y` at all), under these preconditions on
its input (guaranteed by the caller -- you do not need to detect or handle
violations of them):

- `x` is a 1-D NumPy array of `float64`, already **strictly increasing** and
  containing no duplicate, `nan`, or `inf` entries -- i.e. exactly the state
  `z` is in by the time it reaches `_compute_weights` inside the real class
  (`_BarycentricRational.__init__` validates and `np.unique`-deduplicates
  `x` before calling `_compute_weights`; that preprocessing is not part of
  this task and its cost is not part of what's timed).
- `len(x) >= 1`.
- `d` is a Python `int` (or NumPy integer) with `0 <= d < len(x)`.

**Return value**: a 1-D array of shape `(len(x),)`, matching
`FloaterHormannInterpolator(x, y, d=d).weights` elementwise to within
`rtol=1e-9, atol=1e-9`. This is not exact bit-for-bit equality -- these
weights are sums of reciprocal products that can span many orders of
magnitude (values well past `1e10` are ordinary for `n` in the thousands),
so a genuinely different but equally correct summation order can differ from
the pinned implementation at the level of floating-point rounding. A
correct-but-differently-ordered computation stays within `~1e-15` relative
error on realistic grids (measured); a materially wrong computation misses
by orders of magnitude, not by rounding noise.

**Invalid `d`**: matching the pinned code's behavior,
- `d < 0` or `d >= len(x)` must raise `ValueError`.
- a non-integer `d` (e.g. a `float`) must raise `TypeError` (the pinned code
  runs `d = operator.index(d)`).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/interpolate_bary_rational.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.interpolate.FloaterHormannInterpolator` (or its
  base class `_BarycentricRational`, or its `_compute_weights`/`_input_validation`
  methods), and do not recover any of those through introspection, `getattr`
  tricks, reading source at runtime, `importlib`, etc. Calling other ordinary
  NumPy/SciPy primitives (broadcasting, `np.prod`, `np.subtract.outer`,
  linear algebra, ...) is allowed and is how you'd reimplement the formula
  yourself -- the docstring above `FloaterHormannInterpolator` in the pinned
  file gives the closed-form weight formula (equation numbered per
  Floater & Hormann 2007).
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `x`. Hidden correctness and timing
  values (different `n`, different `d`, different point spacing) are used.
- Check your implementation against the pinned source across small edge
  cases (`n=1`, `n=d+1`, several `d` values), before calling it done.

## Scoring

Correctness is a hard gate: shape, dtype, exception behavior, and value
match (per the tolerance above) against the pinned implementation, over a
range of `n` and `d`. It also checks that the solution does not delegate to
`scipy.interpolate.FloaterHormannInterpolator` or its private machinery.

Passing solutions are timed against the pinned original's full construction
call (`FloaterHormannInterpolator(x, y, d=3)`, for some fixed `y`) at the
default `d=3`, across a grid of `n` from the low hundreds up into the tens of
thousands. The score is the geometric mean speedup over that grid. A
separate, larger-`d` case is measured and reported but excluded from the
score -- it exists to check that a solution which only helps at small `d`
doesn't regress or break at larger `d`.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
