# Task: make `scipy.sparse.linalg.expm_multiply` fast at multiple time points

`/workspace/sparse_expm_multiply.py` is a pinned copy of SciPy's
`scipy/sparse/linalg/_expm_multiply.py`. The target is the module-level
function

```python
def expm_multiply(A, B, start=None, stop=None, num=None,
                  endpoint=None, traceA=None):
    ...
```

Read the whole file before changing anything, in particular
`_expm_multiply_interval`, `_expm_multiply_interval_core_0`,
`_expm_multiply_interval_core_1`, `_expm_multiply_interval_core_2`, and the
helper `_expm_multiply_simple_core` that all of them call.

## The mechanism

`expm_multiply` computes the action of the matrix exponential
:math:`e^{tA}B` for one or more time points `t`, without forming the dense
matrix exponential.

```python
if all(arg is None for arg in (start, stop, num, endpoint)):
    X = _expm_multiply_simple(A, B, traceA=traceA)
else:
    X, status = _expm_multiply_interval(A, B, start, stop, num,
                                        endpoint, traceA=traceA)
```

`start`/`stop`/`num`/`endpoint` are `numpy.linspace`-compatible arguments for
requesting the action at several evenly spaced time points at once — this is
documented, ordinary usage (see the function's docstring and its worked
example), not a special or hidden mode. Passing them routes into
`_expm_multiply_interval`, which computes `q = num - 1` (roughly; see the
code for the exact `linspace`/`endpoint` bookkeeping) evenly spaced steps of
size `h`, picks scaling parameters `m_star` (a truncation order) and `s` (a
number of scaling stages) via `_fragment_3_1`, and then dispatches to one of
three helpers depending on how `q` relates to `s`:

- `_expm_multiply_interval_core_0` — used when `q <= s`. Each of the `q`
  output time points is produced by calling `_expm_multiply_simple_core` on
  the *previous* time point's result.
- `_expm_multiply_interval_core_1` — used when `q > s` and `q` is a multiple
  of `s`. For each of `s` stages, it builds an array `K` of `m_star + 1`
  Krylov-like vectors via `K[p] = h * A.dot(K[p-1]) / p`, then for each of
  `d = q // s` sub-steps `k` in that stage, sums `K[0] + sum_p pow(k, p) *
  K[p]` (with an adaptive early-break on the partial sum's norm, checked via
  the module's `_exact_inf_norm` helper) to get that sub-step's result.
- `_expm_multiply_interval_core_2` — the same idea as `core_1` for the case
  where `q` is *not* an exact multiple of `s` (handles the remainder stage
  separately).

All three helpers, and `_expm_multiply_simple_core` itself, are written as
nested Python `for` loops over stages/sub-steps/truncation terms, with sparse
matrix-vector products (`A.dot(...)`) and scalar bookkeeping
(`_exact_inf_norm`, `pow`, `np.exp`) interleaved throughout. Profile before
deciding where to spend your effort — do not assume the first thing that
looks expensive by inspection actually dominates wall time; measure it.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def expm_multiply(A, B, start=None, stop=None, num=None,
                  endpoint=None, traceA=None):
    ...
```

It must behave like `scipy.sparse.linalg.expm_multiply(A, B, start=start,
stop=stop, num=num, endpoint=endpoint, traceA=traceA)` from the pinned
source, for both call shapes:

- **Single time point** (`start`, `stop`, `num`, `endpoint` all left at their
  default `None`): returns :math:`e^{A}B` as a dense `ndarray` with the same
  shape as `B`.
- **Multiple time points** (`start`, `stop`, `num` given — the realistic,
  documented way to request the action at a sequence of times, following
  `numpy.linspace`'s conventions, including `endpoint=False`): returns a
  dense `ndarray` of shape `(num,) + B.shape` (or `(num - 1,) + B.shape` when
  `endpoint=False`), where entry `k` is the action at the `k`-th requested
  time point.

Match the pinned implementation's:

- **Values**: matching to tight floating-point tolerance (not bit-for-bit —
  the pinned code sums terms in a specific order and any reassociation of
  that sum, even a mathematically equivalent one, changes rounding at the
  ~1e-13 to 1e-15 relative level).
- **dtype**: for real `float64` inputs the result is `float64`; if either `A`
  or `B` is complex the result is `complex128`. (`float32` inputs are out of
  scope — see below.)
- **Shape**: as above; `B` may be a 1-D vector or a 2-D matrix (multiple
  columns).
- **`traceA`**: when given, used instead of computing `A`'s trace; must
  affect the result identically to the pinned code (it is used to
  precondition `A` before the rest of the algorithm runs).
- **Error behavior**: raise the same exception type as the pinned code for a
  non-square `A`, an `A`/`B` shape mismatch, and fewer than two requested
  time points (`num=1` with `start`/`stop`/`endpoint` given).
- **Scope**: `A` is a square SciPy sparse array or sparse matrix (any of the
  common formats — CSR, CSC, or an old-style `scipy.sparse.spmatrix` — the
  pinned code only relies on `.dot`, `.trace`, `.shape`, and `scipy.sparse`
  format conversion, all of which every sparse format supports). `B` is a
  dense NumPy `ndarray`, real (`float64`) or complex (`complex128`). Dense
  `ndarray` `A`, `scipy.sparse.linalg.LinearOperator` `A`, sparse `B`, and
  `float32`/`complex64` inputs are out of scope for this task — you do not
  need to support them.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/sparse_expm_multiply.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.sparse.linalg.expm_multiply`, its private
  implementation functions (`_expm_multiply_interval`,
  `_expm_multiply_simple`, `_expm_multiply_simple_core`,
  `_expm_multiply_interval_core_0/1/2`), or recover/call any of those through
  introspection, `getattr` tricks, reading their source at runtime, etc.
  Calling other ordinary NumPy/SciPy primitives — sparse matrix-vector
  products, `scipy.sparse.linalg.onenormest`, `np.tensordot`,
  `scipy.linalg.expm` on a small dense matrix, CPU Torch's batched linear
  algebra, and so on — is allowed and encouraged.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `A`/`B`. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source across small sparse
  matrices of varying density, 1-D and 2-D `B`, `endpoint` True/False,
  explicit `traceA`, real and complex dtypes, and the error cases, before
  calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to tight
floating-point tolerance), shapes, dtypes, and exception behavior against the
pinned implementation over a broad grid of matrix sizes, densities, `B`
shapes, time-point counts, and edge cases (including cases that exercise each
of the three interval branches). It also checks that the solution does not
simply call `scipy.sparse.linalg.expm_multiply` or its private helpers.

Passing solutions are timed against the original on the multi-time-point
call shape (`start`/`stop`/`num` given), over a grid of matrix sizes growing
from a few hundred to a few thousand rows, with density and the number of
requested time points chosen per size (roughly constant nonzeros per row, as
in a typical discretized-operator matrix) to keep each reference call in a
measurable range. At least one single-time-point call (the `start=stop=
num=None` default) is also measured as a regression guard — it is reported
but not scored into the main geometric mean — to catch a solution that wins
on the interval path by breaking or slowing the single-point path.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
