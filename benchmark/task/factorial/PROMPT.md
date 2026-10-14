# Task: make `scipy.special.factorial` fast

`/workspace/special_basic.py` is a pinned copy of SciPy's
`scipy/special/_basic.py`. The target is `factorial(n, exact=False,
extend="zero")` (around line 3059), which routes through the shared
`_factorialx_wrapper` / `_factorialx_array_exact` machinery also used by
`factorial2` and `factorialk`. **This task covers only `factorial`** (the
`k=1` case) — `factorial2`/`factorialk` are out of scope; you do not need to
support them.

Read `_factorialx_wrapper` (around line 2961) and `_factorialx_array_exact`
(around line 2783) before changing anything. Pay close attention to:

- what `exact` actually defaults to,
- how a plain scalar `n`, a 0-d `ndarray` `n`, and a regular array `n` are
  each handled (they are *not* handled identically in the pinned code), and
- what happens for negative, zero, non-integer, and NaN input, and for empty
  arrays.

Create `/workspace/solution.py` containing one top-level function:

```python
def factorial(n, exact=False, extend="zero"):
    ...
```

It must behave exactly like `scipy.special.factorial(n, exact=exact,
extend=extend)` from the pinned source. In particular:

- **Values**: the correct factorial (or its double/complex-extended
  generalization) for every input the pinned implementation accepts.
- **Output dtype**: with `exact=True`, a scalar `n` returns a Python `int`;
  an array `n` returns an `ndarray` whose dtype is an integer type (`int64`
  or the platform `long`) for modest inputs, but switches to **`object`**
  (holding Python `int`s) once the largest value present would overflow
  `int64` — e.g. `21!` and above. Get this dtype-switch threshold right; it
  is not optional. With `exact=False`, a scalar returns `numpy.float64` and
  an array returns a float `ndarray` (or complex, only reachable through
  `extend="complex"`).
- **Scalar-vs-array-ness**: a plain Python/NumPy scalar `n` must produce a
  scalar result (a Python `int` or a `numpy.float64`, not a length-1 array).
  A 0-d `ndarray` input must produce a 0-d `ndarray` output — this is a real
  distinction in the pinned code, not an oversight; do not collapse it to a
  scalar or to a 1-d array. Non-scalar array input preserves shape.
- **Negative / zero / non-integer / NaN input** under the default
  `extend="zero"`: negative `n` returns `0` (as an `int` when `exact=True`,
  as `np.float64(0.0)` otherwise); `n` equal to `0` or `1` returns `1`; NaN
  input returns NaN (it is a valid, non-error input, not just for `exact=False` since `exact=True` can't
  even reach a NaN — see below); non-integer or complex `n` is rejected
  unless `extend="complex"` is passed, and `exact=True` combined with a
  non-integer dtype (or with `extend="complex"`) must raise `ValueError` —
  match the exception type and the triggering condition, not necessarily the
  exact message text.
- **Empty arrays**: return an empty array. With `exact=True` this only needs
  to work for an empty *integer*-dtype array (an empty default-dtype
  `np.array([])` is `float64` and is correctly rejected by the pinned code
  when `exact=True`, matching the non-integer-dtype rule above — do not special
  case around this).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/special_basic.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.special.factorial` (or recover/call that target
  through introspection — `getattr`, `importlib`, `inspect`, reading
  installed scipy source, etc.). Calling other ordinary NumPy/SciPy/Torch
  primitives (e.g. `scipy.special.gamma`, `math.factorial`, `math.gamma`) is
  allowed and expected.
- Do not special-case a disclosed benchmark input shape, inspect caller
  state, or cache/memoize results keyed on input object identity. Hidden
  correctness and timing inputs are used, including array sizes and
  duplication patterns not shown above.
- Write a correct baseline first (e.g. a straightforward per-element
  computation), then optimize. Test it against the pinned source across
  scalars, 0-d arrays, empty arrays, small and large arrays, arrays with only
  a few distinct values repeated many times, arrays where almost every value
  is unique, negative and non-integer input, and both `exact=True` and
  `exact=False`.

## Scoring

Correctness is a hard gate. The verifier compares values, dtypes, shapes,
scalar-vs-array-ness, and raised exceptions against the pinned implementation
(and, where applicable, against an independent `math.factorial` oracle).

Passing solutions are timed against the original. The score is the geometric
mean speedup over a grid that crosses **array size** with **duplication
density** — how many *distinct* values of `n` occur in the array, ranging
from arrays with only a handful of unique values (heavy duplication) to
arrays where nearly every value in the array is unique — at both the default
`exact` setting and explicitly at `exact=True`. The pinned exact-array path
recomputes a full-array boolean-mask scatter (`out[n == v] = ...`) once per
distinct value of `n`, so its cost grows with the *number of unique values*,
not just the array size; that mismatch is the axis this task rewards fixing.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
