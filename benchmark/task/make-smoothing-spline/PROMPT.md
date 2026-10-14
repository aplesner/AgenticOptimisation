# Task: make `scipy.interpolate.make_smoothing_spline` fast

`/workspace/interpolate_bsplines.py` is a pinned copy of SciPy's
`scipy/interpolate/_bsplines.py`. The target is the module-level function
`make_smoothing_spline(x, y, w=None, lam=None, *, axis=0)`. Read it in full,
along with the two helpers it calls when `lam` is not given —
`_compute_optimal_gcv_parameter` and its nested `compute_b_inv` /
`compute_banded_symmetric_XT_W_Y` / `_gcv` — before changing anything.

## What the function does, and where the cost is

Given `x` (strictly increasing abscissas) and `y` (ordinates, optionally with
extra batch dimensions), `make_smoothing_spline` fits a natural cubic
smoothing spline that trades off closeness to the data against curve
smoothness, controlled by a regularization parameter `lam`. `lam=None` is the
default, **and it is the reason most callers use this function**: with
`lam=None`, the function picks an optimal `lam` itself via generalized
cross-validation (GCV), searching with `scipy.optimize.minimize_scalar`.
Passing an explicit `lam` skips that search entirely and is cheap regardless
of `n`.

Each GCV search evaluates its objective (`_gcv`) roughly three dozen times.
Every evaluation calls `compute_b_inv`, which computes 3 central bands of a
banded matrix inverse via the Hutchinson-de Hoog recurrence — an inherently
sequential, small-bandwidth (bandwidth 3) recurrence over `n` positions.
The pinned code computes each recurrence step through a nested Python
function, `find_b_inv_elem`, containing its own small loop with `abs()` and
`min()` builtin calls per element. Profile the default (`lam=None`) path
before doing anything else, at a few values of `n`, to see where the time
actually goes.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def make_smoothing_spline(x, y, w=None, lam=None, *, axis=0):
    ...
```

(`axis` is keyword-only, matching the pinned signature — a positional 5th
argument must raise `TypeError`, exactly like the pinned function.)

It must behave like `scipy.interpolate.make_smoothing_spline(x, y, w=w,
lam=lam, axis=axis)` from the pinned source:

- **Return value**: a `scipy.interpolate.BSpline` object (or matching
  duck-type — the verifier calls it) with the same knot vector `t` and
  coefficient array `c` shape/dtype as the pinned implementation, and which
  evaluates to the same curve.
- **Shape contract**: `x` has shape `(n,)`, `n >= 5`; `y` has shape
  `(n, ...)` with `n` along `axis` (default axis 0) and arbitrary trailing
  batch dimensions; `w`, if given, has shape `(n,)`.
- **Validation / exceptions** (match exception type): non-ascending `x`,
  `n <= 4`, mismatched `x`/`y` shapes, and non-positive weights all raise
  `ValueError` in the pinned code — reproduce that, not a crash or a silent
  wrong answer.
- **Tolerance**: with an explicit `lam`, the whole computation is a
  deterministic banded linear solve with no search involved, so match the
  pinned output tightly. With the default `lam=None`, GCV's bounded scalar
  optimizer is genuinely sensitive to the order and rounding of the
  floating-point operations that produce its objective values — a
  differently-vectorized but equally-correct implementation can legitimately
  converge to a very slightly different `lam`, which the verifier's
  tolerance accounts for. This is not a license to be sloppy: it is a
  documented, measured property of the optimizer, and the tolerance is
  calibrated tightly around it, not to machine epsilon and not loose enough
  to hide a real bug.

`n` in realistic use ranges from a few dozen up to a few thousand points.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/interpolate_bsplines.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.interpolate.make_smoothing_spline` or to its
  private helper `_compute_optimal_gcv_parameter` (or recover either through
  introspection, `getattr` tricks, reading source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — including `scipy.linalg.
  cholesky_banded`, `scipy.linalg.solve_banded`, `scipy.optimize.
  minimize_scalar`, `scipy.interpolate.BSpline` and its `design_matrix` /
  `construct_fast` — is allowed; none of those is the algorithm this task
  asks you to reimplement.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `x`/`y`. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source across small `n`, an
  explicit `lam`, weighted fits, multi-column `y`, and a non-default `axis`,
  before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares the returned spline's
knots, coefficient shape/dtype, and evaluated curve against the pinned
implementation, over a grid of `n`, explicit vs. default `lam`, weights, and
`y` batch shapes. It also checks that the solution does not simply call
`scipy.interpolate.make_smoothing_spline` (or its GCV helper).

Passing solutions are timed against the original on identical inputs, at the
default `lam=None`, across a range of `n`. The score is the geometric mean
speedup over that range.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
