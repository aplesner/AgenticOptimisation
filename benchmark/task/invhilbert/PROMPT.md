# Task: make `scipy.linalg.invhilbert` fast

`/workspace/special_matrices.py` is a pinned copy of SciPy's
`scipy/linalg/_special_matrices.py`. The target is the module-level function
`invhilbert(n, exact=False)`. Read it before changing anything. (The same
file also defines `pascal`/`invpascal`, which are different functions with
their own tasks — this task is about `invhilbert`, called directly, at its
own default arguments. `invhilbert`'s default is `exact=False`, the opposite
of `pascal`/`invpascal`'s `exact=True` default; don't assume anything you
know about those tasks' dtype thresholds carries over here.)

The pinned implementation:

```python
def invhilbert(n, exact=False):
    from scipy.special import comb
    if exact:
        if n > 14:
            dtype = object
        else:
            dtype = np.int64
    else:
        dtype = np.float64
    invh = np.empty((n, n), dtype=dtype)
    for i in range(n):
        for j in range(0, i + 1):
            s = i + j
            invh[i, j] = ((-1) ** s * (s + 1) *
                          comb(n + i, n - j - 1, exact=exact) *
                          comb(n + j, n - i - 1, exact=exact) *
                          comb(s, i, exact=exact) ** 2)
            if i != j:
                invh[j, i] = invh[i, j]
    return invh
```

So for every entry `(i, j)` with `j <= i`, it calls `scipy.special.comb`
three times (as scalar Python calls) and mirrors the result into `(j, i)`.
This is an O(n^2) loop of scalar calls into `comb`, run whether or not
`exact` is requested.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def invhilbert(n, exact=False):
    ...
```

It must behave like `scipy.linalg.invhilbert(n, exact=exact)` from the
pinned source:

- **Shape**: `(n, n)`. `n == 0` returns an empty `(0, 0)` array; negative `n`
  must raise the same exception the pinned code raises (it fails inside
  `np.empty` with a `ValueError` about negative dimensions).
- **Values**: exact numeric match to the pinned implementation, for both
  `exact=True` and `exact=False`.
- **dtype** — read the pinned code's actual thresholds:
  - `exact=True`: the result is `np.int64` for `n <= 14`, and an `object`
    array of Python `int`s for `n > 14`. (Note this threshold is `14`, not
    the `34`/`35` boundary used by `pascal`/`invpascal` in the same file —
    Hilbert-matrix-inverse entries blow past 64-bit range far sooner than
    Pascal-matrix entries do.)
  - `exact=False`: the result is always `np.float64`, for every `n`.
- Note that `exact=False` (the default) is not merely a lower-precision
  version of the same numbers as `exact=True` for large `n` — float64
  overflows to `inf` for some entries once `n` is large enough. That is
  correct, expected behavior of the pinned function itself; match it exactly
  (an `inf` in your output where the pinned original also has `inf`, at the
  same position, is a pass — not a bug to route around).

`n` is a plain Python/NumPy integer scalar, not an array; there is nothing to
broadcast and nothing to avoid mutating.

Optimize for `n` from the small edge cases up through several hundred, at
the default `exact=False`.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/special_matrices.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.linalg.invhilbert` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives (including
  `scipy.special.comb`, `scipy.linalg.hilbert`, `numpy.linalg.inv`, ...) is
  allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `n`. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small edge cases
  (`n = 0, 1, 2`), the `n=14`/`n=15` dtype boundary, a mid-size grid, and
  both `exact` settings, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (exact integer
equality where the pinned implementation is exact, `allclose` on the float
path — including `inf` matching `inf` at the same position), shapes, dtypes,
and exception behavior against the pinned implementation over a broad grid
of `n` and both `exact` settings. It also checks that the solution does not
simply call `scipy.linalg.invhilbert`.

Passing solutions are timed against the original on identical inputs at the
default `exact=False`, over a grid of `n`. The score is the geometric mean
speedup over that grid. An `exact=True` case and a tiny-`n` case are also
measured and must still be correct, but are reported as unscored regression
guards rather than folded into the main geometric mean — to catch a solution
that wins on the scored `exact=False` path by breaking, ignoring, or slowing
the `exact=True` path or degrading badly at small `n`.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
