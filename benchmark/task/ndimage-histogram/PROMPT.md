# Task: make `scipy.ndimage.histogram` fast on the labeled path

`/workspace/ndimage_measurements.py` is a pinned copy of SciPy's
`scipy/ndimage/_measurements.py`. The target is the module-level function
`histogram(input, min, max, bins, labels=None, index=None)`. Read it in full,
along with `labeled_comprehension`, which it calls internally — before
changing anything.

## The mechanism

`histogram` computes bin counts of `input`'s values within `[min, max]`,
optionally restricted to one or more labeled regions:

```python
def histogram(input, min, max, bins, labels=None, index=None):
    _bins = np.linspace(min, max, bins + 1)

    def _hist(vals):
        return np.histogram(vals, _bins)[0]

    return labeled_comprehension(input, labels, index, _hist, object, None,
                                 pass_positions=False)
```

All of the actual work happens inside `labeled_comprehension`. When `labels`
is `None`, `labeled_comprehension` takes an early-return path and calls
`_hist` exactly once on the raveled input — this is a plain, already-fast
`np.histogram` call and is **not** the optimization target; there is nothing
to speed up when `labels=None`.

The target is the branch that runs when `labels` and `index` (an array of
several label values) are both given — the realistic call shape, e.g. after
`labeled_array, n = ndimage.label(image)` followed by
`histogram(image, lo, hi, nbins, labels=labeled_array, index=np.arange(1, n+1))`.
In that branch, `labeled_comprehension`:

1. sorts the (raveled, masked-to-the-relevant-label-range) `input`/`labels`
   pairs by label with `argsort`,
2. uses `searchsorted` to find each requested label's `[lo, hi)` slice
   boundary in the sorted array, and
3. **loops in Python once per entry of `index`**, slicing out that label's
   values and calling `_hist` (i.e. `np.histogram(vals, _bins)`) on just that
   slice.

Step 3 is a pure-Python `for` loop whose body is one `np.histogram` call per
label. `np.histogram` itself is a fairly heavy, general-purpose function (it
validates and normalizes its `bins` argument and does its own internal
bin-edge search over the slice) — paying its full call overhead once per
label, instead of once per histogram job, is where the cost concentrates.
This is the headroom to exploit.

`index` values that do not appear anywhere in `labels` fall through to the
per-entry `default` (`None` here, since `histogram` passes `default=None` to
`labeled_comprehension`) rather than raising — match this.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def histogram(input, min, max, bins, labels=None, index=None):
    ...
```

It must behave like `scipy.ndimage.histogram(input, min, max, bins,
labels=labels, index=index)` from the pinned source:

- **`labels=None`** (regardless of `index`, except see the error case below):
  returns a single 1-D `ndarray` of length `bins` — the histogram of every
  value in `input` within `[min, max]`, dtype matching whatever
  `np.histogram` produces (an integer count dtype).
- **`labels` given, `index=None`**: returns a single 1-D `ndarray` of length
  `bins` — the histogram restricted to elements where `labels > 0`.
- **`labels` given, `index` a scalar** (a plain Python/NumPy int, not a
  sequence): returns a single 1-D `ndarray` of length `bins`, restricted to
  elements where `labels == index`.
- **`labels` given, `index` a sequence/array of label values** (the realistic
  case): returns an `ndarray` of dtype `object` and shape `(len(index),)`,
  where element `i` is either a 1-D `ndarray` of length `bins` (the histogram
  for `index[i]`) or Python `None` if `index[i]` does not occur anywhere in
  `labels`.
- **`index` given but `labels=None`**: raises `ValueError` (pinned message:
  `"index without defined labels"`).
- **`labels` not broadcastable to `input`'s shape**: raises the same
  exception type the pinned code raises (a `ValueError` from
  `np.broadcast_arrays`).
- **`bins` must yield strictly increasing bin edges** (`min < max`); if not,
  match the pinned code's exception type (it comes from `np.histogram`
  rejecting non-monotonic bin edges).
- **Values**: exact integer match to the pinned implementation — histogram
  counts are integers; there is no floating-point tolerance here, including
  for the sub-arrays inside an `object`-dtype result.
- **Scope**: `input` and `labels` are real-valued (float or integer) N-D
  NumPy arrays, broadcastable to a common shape (in practice usually
  identical shape, as produced by `ndimage.label`). `min`, `max` are plain
  Python numbers with `min < max`. `bins` is a positive Python `int`. Labels
  are the small, non-negative, contiguous-ish integers that `ndimage.label`
  produces (`0` for background, `1..n` for the `n` labeled features); you do
  not need to handle arbitrary huge or negative label values.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/ndimage_measurements.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.ndimage.histogram` (or recover/call that target
  through introspection, `getattr` tricks, the deprecated
  `scipy.ndimage.measurements` alias module, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives (`np.histogram`,
  `np.bincount`, `np.searchsorted`, `np.unique`, `scipy.stats.binned_statistic`,
  ...) is allowed and encouraged.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `input`/`labels`/`index`. Hidden
  correctness and timing values are used.
- Test your implementation against the pinned source across `labels=None`,
  `labels` with `index=None`, scalar `index`, array `index` (including
  values missing from `labels`), and the error cases, before calling it
  done.

## Scoring

Correctness is a hard gate. The verifier compares values (exact integer
equality, including element-by-element through `object`-dtype results),
shapes, dtypes, and exception behavior against the pinned implementation over
a broad grid of input sizes, label counts, `index` shapes, and edge cases. It
also checks that the solution does not simply call `scipy.ndimage.histogram`.

Passing solutions are timed against the original on the realistic
`labels`+array-`index` call shape, over a grid of label counts at a fixed
image size. At least one timing case uses `labels=None` (no labels at all)
as a regression guard — that case has no exploitable Python-loop overhead in
the pinned code to begin with, so it is reported but not scored into the main
geometric mean; a solution that speeds up the labeled path by breaking or
slowing the unlabeled path will show it there.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
