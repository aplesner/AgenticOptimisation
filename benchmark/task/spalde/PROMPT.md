# Task: make `scipy.interpolate.spalde` fast

`/workspace/interpolate_fitpack_impl.py` is a pinned copy of SciPy's
`scipy/interpolate/_fitpack_impl.py`. The target is the module-level function
`spalde(x, tck)`. Read it in full, along with `splev`, `splint`, and `sproot`
just above/below it in the same file (they share the same tck-unpacking
idiom), before changing anything.

## The contract

`tck` is a 3-tuple `(t, c, k)`: `t` is a 1-D array of knots, `c` is a 1-D
array of B-spline coefficients (the kind of `tck` produced by `splrep` or
`UnivariateSpline`), and `k` is the integer degree. (The pinned file's
`spalde` also has a branch for *parametric* `tck`s, where `c` is itself a
sequence of coefficient arrays — that branch is out of scope for this task;
your solution will never be called with one.)

`x` is a query point or an array of query points at which to evaluate the
spline and all its derivatives up to and including order `k`. It must satisfy
`t[k] <= x <= t[n-k-1]` for every point (where `n = len(t)`); the pinned code
raises `TypeError` for any point outside that range.

Read the pinned function's return-shape convention carefully — it is not
uniform: a query of exactly one point (a bare scalar, or an array containing
a single value) returns a plain 1-D array of length `k+1` (the spline value
and its `1..k`-th derivatives, in order); a query of more than one point
returns a **list** of such length-`k+1` arrays, one per query point, in
input order. An empty `x` raises `IndexError`, matching the pinned code's own
behavior (it indexes `x[0]` unconditionally on the single-point path).

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def spalde(x, tck):
    ...
```

It must behave like `scipy.interpolate.spalde(x, tck)` from the pinned
source, restricted to the non-parametric case described above:

- **Values**: match the pinned implementation to machine precision — both
  the pinned code and any correct reimplementation ultimately evaluate the
  same compiled B-spline basis, so there is no numerical excuse for anything
  looser than `~1e-12` relative.
- **Shape/type**: exactly the return-shape convention above (unwrapped
  `(k+1,)` array for a single point, `list` of `(k+1,)` arrays for more than
  one).
- **dtype**: `float64` throughout.
- **Exceptions**: a point outside `[t[k], t[n-k-1]]` raises `TypeError`; an
  empty `x` raises `IndexError`. Matching the exception *type* is what is
  checked, not the exact message.

`x` may be a plain Python float, a 0-d array, a Python list, or a 1-D array
of any length `>= 0`. `tck`'s arrays may be plain Python lists or numpy
arrays; do not assume `t`/`c` are already `float64` numpy arrays.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/interpolate_fitpack_impl.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.interpolate.spalde` (or recover/call that target
  through introspection, `getattr` tricks, dynamically importing the private
  module that defines it, reading its source at runtime, etc.). Calling other
  ordinary NumPy/SciPy primitives — including `scipy.interpolate.splev`,
  `scipy.interpolate.splder`, `scipy.interpolate.BSpline` and its methods —
  is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `x`/`tck`. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source across small edge cases
  (a single point, a handful of points, points exactly on the domain
  boundary, out-of-domain points, an empty array) and a range of batch
  sizes, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values, shapes, dtypes,
and exception behavior against the pinned implementation over a grid of
`tck`s (varying degree `k` and knot count) and query batches ranging from a
single point up to hundreds of thousands of points. It also checks that the
solution does not simply call `scipy.interpolate.spalde`.

Passing solutions are timed against the original on identical inputs, at a
range of batch sizes. The score is the geometric mean speedup over that
range.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
