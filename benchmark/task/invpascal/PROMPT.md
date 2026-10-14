# Task: make `scipy.linalg.invpascal` fast

`/workspace/special_matrices.py` is a pinned copy of SciPy's
`scipy/linalg/_special_matrices.py`. The target is the module-level function
`invpascal(n, kind='symmetric', exact=True)`. Read it (and `pascal`, which it
calls for `kind='lower'`/`'upper'`) before changing anything.

Note the default arguments: `kind='symmetric'` and `exact=True` are both
defaults, so a bare `invpascal(n)` call takes the slow path. For
`kind='symmetric'`, the pinned implementation is a triple-nested Python loop
over `(i, j, k)` that calls `scipy.special.comb` twice per iteration — O(n^3)
calls into a scalar Python function. For `kind='lower'`/`'upper'` it instead
delegates to `pascal(n, kind, exact)` (an O(n^2) nested loop over `(i, j)`)
and then flips alternating signs with a Toeplitz multiply.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def invpascal(n, kind='symmetric', exact=True):
    ...
```

It must behave like `scipy.linalg.invpascal(n, kind=kind, exact=exact)` from
the pinned source:

- **Shape**: `(n, n)`. `n == 0` returns an empty `(0, 0)` array; negative `n`
  must raise the same exception the pinned code raises (it fails inside
  `np.empty`/`np.zeros` with a `ValueError` about negative dimensions).
- **Values**: exact numeric match to the pinned implementation, for every
  `kind` and `exact` combination.
- **dtype** — read the pinned code's actual thresholds, not just the
  docstring (they disagree at the boundary):
  - `exact=True`: the result is `np.int64` for `n <= 34`, and an `object`
    array of Python `int`s for `n >= 35`. This holds for all three `kind`
    values.
  - `exact=False`: the result is always `np.float64`.
- **Invalid `kind`**: raises `ValueError` (the pinned message is
  `"'kind' must be 'symmetric', 'lower' or 'upper'."`) — match the exception
  type.

`n` is a plain Python/NumPy integer scalar, not an array; there is nothing to
broadcast and nothing to avoid mutating.

Optimize for `n` from the small edge cases up through several hundred (the
`kind='symmetric'` path is the O(n^3) one and dominates at moderate `n`; the
`kind='lower'`/`'upper'` path is already O(n^2) in the pinned code but is
still implemented as scalar Python loops and has headroom too).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/special_matrices.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.linalg.invpascal` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives (including
  `scipy.special.comb`, `scipy.linalg.toeplitz`, matrix multiplication, ...)
  is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `n`. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small edge cases
  (`n = 0, 1, 2`), a mid-size grid, all three `kind` values, and both
  `exact` settings, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (exact integer
equality where the pinned implementation is exact, `allclose` on the float
path), shapes, dtypes, and exception behavior against the pinned
implementation over a broad grid of `n`, `kind`, and `exact`. It also checks
that the solution does not simply call `scipy.linalg.invpascal`.

Passing solutions are timed against the original on identical inputs at the
default `exact=True`. The score is the geometric mean speedup over a grid of
`n` and both `kind` values (`'symmetric'` and one of `'lower'`/`'upper'`).

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
