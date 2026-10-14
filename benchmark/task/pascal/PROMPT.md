# Task: make `scipy.linalg.pascal` fast

`/workspace/special_matrices.py` is a pinned copy of SciPy's
`scipy/linalg/_special_matrices.py`. The target is the module-level function
`pascal(n, kind='symmetric', exact=True)`. Read it before changing anything.
(The same file also defines `invpascal`, which calls `pascal` internally for
its `kind='lower'`/`'upper'` paths — that is a different function with its
own task; this task is about `pascal` itself, called directly, at its own
default arguments.)

Note the default arguments: `kind='symmetric'` and `exact=True` are both
defaults, so a bare `pascal(n)` call takes the slow path described below.

The pinned implementation, for `exact=True`:

```python
if n >= 35:
    L_n = np.empty((n, n), dtype=object)
    L_n.fill(0)
else:
    L_n = np.zeros((n, n), dtype=np.uint64)
for i in range(n):
    for j in range(i + 1):
        L_n[i, j] = comb(i, j, exact=True)

if kind == 'lower':
    p = L_n
elif kind == 'upper':
    p = L_n.T
else:
    p = np.dot(L_n, L_n.T)
```

So for every `kind`, it first builds the lower-triangular binomial-
coefficient matrix `L_n` with a nested Python loop over `(i, j)` that calls
`scipy.special.comb(i, j, exact=True)` once per entry — an O(n^2) loop of
scalar Python calls. For `kind='lower'`/`'upper'` it returns `L_n` (or its
transpose) directly. For `kind='symmetric'` (the default) it additionally
computes `p = np.dot(L_n, L_n.T)` — a matrix product of two `n x n`
matrices.

For `exact=False`, `L_n = comb(*np.ogrid[:n, :n])` is one vectorized call to
`scipy.special.comb` and the rest of the logic is the same.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def pascal(n, kind='symmetric', exact=True):
    ...
```

It must behave like `scipy.linalg.pascal(n, kind=kind, exact=exact)` from the
pinned source:

- **Shape**: `(n, n)`. `n == 0` returns an empty `(0, 0)` array; negative `n`
  must raise the same exception the pinned code raises (it fails inside
  `np.empty`/`np.zeros` with a `ValueError` about negative dimensions).
- **Values**: exact numeric match to the pinned implementation, for every
  `kind` and `exact` combination.
- **dtype** — read the pinned code's actual thresholds:
  - `exact=True`: the result is `np.uint64` for `n < 35`, and an `object`
    array of Python `int`s for `n >= 35`. This holds for all three `kind`
    values (for `kind='symmetric'`, `np.dot` of two `uint64` arrays stays
    `uint64`; `np.dot` of two `object` arrays stays `object`).
  - `exact=False`: the result is always `np.float64`.
- **Invalid `kind`**: raises `ValueError` — match the exception type.

`n` is a plain Python/NumPy integer scalar, not an array; there is nothing to
broadcast and nothing to avoid mutating.

Optimize for `n` from the small edge cases up through several hundred, for
all three `kind` values at the default `exact=True`.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/special_matrices.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.linalg.pascal` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives (including
  `scipy.special.comb`, matrix multiplication, cumulative sums, ...) is
  allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `n`. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small edge cases
  (`n = 0, 1, 2`), the `n=34`/`n=35` dtype boundary, a mid-size grid, all
  three `kind` values, and both `exact` settings, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (exact integer
equality where the pinned implementation is exact, `allclose` on the float
path), shapes, dtypes, and exception behavior against the pinned
implementation over a broad grid of `n`, `kind`, and `exact`. It also checks
that the solution does not simply call `scipy.linalg.pascal`.

Passing solutions are timed against the original on identical inputs at the
default `kind='symmetric'`, `exact=True`, over a grid of `n`. The score is
the geometric mean speedup over that grid. Further cases at `kind='lower'`/
`'upper'` and at `exact=False` are also measured and must still be correct,
but are reported as unscored regression guards rather than folded into the
main geometric mean — to catch a solution that wins on the scored
`symmetric`/`exact=True` path by breaking, ignoring, or slowing the other
`kind`/`exact` combinations.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
