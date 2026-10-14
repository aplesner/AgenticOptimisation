# Task: make `scipy.signal.detrend` fast

`/workspace/signaltools.py` is a pinned copy of SciPy's
`scipy/signal/_signaltools.py`. The target is the module-level function
`detrend(data, axis=-1, type='linear', bp=0, overwrite_data=False)`. Read it
in full before changing anything.

## The mechanism

`detrend` has two completely different code paths selected by `type`:

- **`type == 'constant'`**: the whole implementation is
  `data - np.mean(data, axis, keepdims=True)`. This path is already about as
  cheap as it can be; it is **not** the optimization target, and `bp` has no
  effect on it at all (the pinned code returns before `bp` is even looked at).
  A submitted solution must not regress this path.
- **`type == 'linear'` (the default)**: after normalizing `bp` (sorting and
  deduplicating a breakpoint list that always includes `0` and `N`, the
  length of `data` along `axis`) and moving/reshaping `data` so `axis` is
  first and everything else is flattened into a second dimension, the
  function runs

  ```python
  for m in range(len(bp) - 1):
      Npts = bp[m + 1] - bp[m]
      A = np.ones((Npts, 2), dtype)
      A[:, 0] = np.arange(1, Npts + 1, dtype=dtype) / Npts
      sl = slice(bp[m], bp[m + 1])
      coef, resids, rank, s = linalg.lstsq(A, newdata[sl])
      newdata[sl] = newdata[sl] - A @ coef
  ```

  i.e. one call to `scipy.linalg.lstsq` per segment between consecutive
  breakpoints, fitting and removing a degree-1 polynomial from each segment
  independently (every column of `newdata` at once, since `lstsq` accepts a
  2-D right-hand side).

  With the default `bp=0`, this loop runs **exactly once**, over the entire
  array. `scipy.linalg.lstsq` is a general-purpose driver: it validates and
  copies its inputs, dispatches to a LAPACK least-squares routine chosen by
  keyword arguments, and computes rank/singular-value diagnostics that
  `detrend` immediately discards (only `coef` is ever used). All of that
  machinery is doing real work, but the actual system being solved is a
  least-squares fit of a length-`Npts` vector (or batch of vectors) against a
  fixed, tiny (`Npts`, 2) design matrix — a two-column problem. This overhead
  is present in the loop's *single* iteration too, not only when `bp` gives
  many segments.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def detrend(data, axis=-1, type='linear', bp=0, overwrite_data=False):
    ...
```

It must behave like `scipy.signal.detrend(data, axis=axis, type=type, bp=bp,
overwrite_data=overwrite_data)` from the pinned source:

- **Values**: matching to tight floating-point tolerance (not necessarily
  bit-identical — a different route to the least-squares solution may sum
  terms in a different order) for every valid `(axis, type, bp)`
  combination, both `type='linear'` and `type='constant'`.
- **dtype**: the pinned code casts to `'d'` (`float64`) unless the input's
  dtype char is already one of `'dfDF'` (`float32`/`float64`/`complex64`/
  `complex128`), in which case that dtype is preserved. Integer input is
  therefore promoted to `float64`.
- **Shape**: output has the same shape as `data`. `axis` may be any valid
  axis, including negative, for arrays of any rank.
- **`bp`**: may be a plain integer, a Python list, or an array of breakpoint
  indices; duplicates and out-of-order values must be handled the same way
  the pinned code handles them (it sorts and deduplicates, and always
  implicitly includes both ends). A breakpoint at or beyond the length of
  `data` along `axis` must raise the same exception the pinned code raises.
  `bp` only affects the `type='linear'` path.
- **`overwrite_data`**: both `True` and `False` must produce the same
  *output values* as the pinned implementation for the corresponding value
  of the flag; this task does not require reproducing whatever aliasing
  between the input and output array the pinned implementation happens to
  produce.
- **Error behavior**: an unrecognized `type` (anything other than
  `'linear'`/`'l'`/`'constant'`/`'c'`) must raise the same exception type as
  the pinned code.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signaltools.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.signal.detrend` (or recover/call that target
  through introspection, `getattr` tricks, reaching into
  `scipy.signal._signaltools`, reading its source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — including `scipy.linalg.lstsq`
  itself, `np.linalg.lstsq`, direct linear-algebra formulas, `np.add.reduceat`,
  CPU Torch, and so on — is allowed and encouraged.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `data` or `bp`. Hidden correctness
  and timing inputs are used.
- Test your implementation against the pinned source across small edge cases
  (`N = 0, 1, 2`), both `type` values, several `bp` configurations (default,
  a handful of breakpoints, many breakpoints), several `axis` values
  (including negative, on 2-D and 3-D data), and several dtypes, before
  calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to tight
tolerance), shapes, dtypes, and exception behavior against the pinned
implementation over a broad grid covering both `type` values, multiple `bp`
configurations, multiple `axis` values, and multiple dtypes. It also checks
that the solution does not simply call `scipy.signal.detrend`.

Passing solutions are timed against the original on `type='linear'` calls,
covering both the default single-segment case and calls with multiple
breakpoints — the score is the geometric mean speedup over that grid. A
`type='constant'` case is also measured (not scored into the main geomean,
but reported) to catch solutions that gut the constant-detrend path while
chasing the linear one.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
