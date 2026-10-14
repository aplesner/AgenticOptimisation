# Task: make `scipy.signal.find_peaks_cwt` fast

`/workspace/signal_peak_finding.py` is a pinned copy of SciPy's
`scipy/signal/_peak_finding.py`. The target is the module-level function
`find_peaks_cwt(vector, widths, wavelet=None, max_distances=None,
gap_thresh=None, min_length=None, min_snr=1, noise_perc=10,
window_size=None)`. Read the whole pinned file before changing anything,
in particular `_cwt`/`_ricker` (imported from `scipy.signal._wavelets`),
`_boolrelextrema`, `_identify_ridge_lines`, and `_filter_ridge_lines`, all of
which `find_peaks_cwt` calls in sequence.

The algorithm has three stages, run in this order:

1. **Continuous wavelet transform.** Convolve `vector` with `wavelet(width)`
   for every `width` in `widths`, producing a 2-D `(len(widths), len(vector))`
   matrix. This is a handful of `scipy.signal.convolve` calls.
2. **Ridge-line identification** (`_identify_ridge_lines`). Find relative
   maxima row-by-row in the CWT matrix and link them across rows into
   "ridge lines" using a Python loop over rows (not over columns).
3. **Ridge-line filtering** (`_filter_ridge_lines`). For every ridge line,
   compare its peak CWT value against a local noise floor and drop lines
   below the SNR threshold. The noise floor is computed once per **column**
   of the CWT matrix's first row: for each of the `len(vector)` columns, it
   slices out a `window_size`-wide (clipped at the array edges) neighborhood
   of that one row and calls `scipy.stats.scoreatpercentile` on it — a
   Python `for` loop of length `len(vector)`, each iteration re-sorting a
   small array from scratch.

Profiling on realistic inputs (signal lengths in the tens of thousands,
`widths` a few dozen long) shows this third stage — the per-column
`scoreatpercentile` noise-floor loop inside `_filter_ridge_lines` — is where
the large majority of wall-clock time goes, not the wavelet convolution in
stage 1. Stage 2's ridge-linking loop is also pure Python but is a smaller
share. Do not assume the CWT convolution is the bottleneck just because it
looks like the "real" signal-processing step; measure before optimizing.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def find_peaks_cwt(vector, widths, wavelet=None, max_distances=None,
                    gap_thresh=None, min_length=None, min_snr=1,
                    noise_perc=10, window_size=None):
    ...
```

It must behave like `scipy.signal.find_peaks_cwt` from the pinned source:

- **`vector`**: 1-D array-like. **`widths`**: a scalar or 1-D array-like (the
  pinned code applies `np.atleast_1d` to it; do the same).
- **Return value**: a 1-D array of the indices into `vector` where peaks were
  found, sorted ascending.
- **dtype/shape** — match the pinned implementation's actual behavior,
  including its edge case: when no ridge line survives filtering, the pinned
  code builds the result from an empty Python list, so the returned array has
  shape `(0,)` and dtype `float64` — *not* an integer dtype. When one or more
  peaks are found, the dtype is integer. Your solution must reproduce this
  exactly, for the same reason `invpascal` requires exact dtype matching:
  hidden tests check it.
- **`wavelet`**: if provided, it is a callable `wavelet(points, width)` →
  1-D array to convolve with `vector`; do not assume it is the default Ricker
  wavelet.
- **Exceptions**: an empty `vector` raises (via the convolution step) — match
  the pinned implementation's exception type. Do not add validation the
  pinned code doesn't have, and don't suppress errors it does raise.
- All other keyword arguments (`max_distances`, `gap_thresh`, `min_length`,
  `min_snr`, `noise_perc`, `window_size`) behave exactly as documented in the
  pinned source's docstring, with the same defaults.
- **Tolerance**: outputs are peak *indices* (integers), so correctness is
  exact equality of shape, dtype, and values — no floating tolerance is
  applied to the returned array. (Internally you may compute noise floors
  etc. in floating point however you like; what's checked is the final
  integer index array.)

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_peak_finding.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.signal.find_peaks_cwt` (or recover/call that
  target through introspection, `getattr` tricks, dynamic `importlib` loads,
  reading its source at runtime, etc.). The same goes for pulling
  `_filter_ridge_lines`, `_identify_ridge_lines`, or `_boolrelextrema` out of
  the installed `scipy.signal._peak_finding` module — those three functions
  *are* the algorithm this task asks you to reimplement, so importing them
  from the installed SciPy instead of writing your own is delegation by
  another name.
- You *are* free to use ordinary NumPy/SciPy primitives to build your own
  implementation of any stage — convolution functions, percentile/order-
  statistic functions, sliding-window utilities, `scipy.signal._wavelets`'s
  `_cwt`/`_ricker` for the wavelet stage, etc. Nothing about stage 1 (the
  convolution) is off-limits; it is simply not where the time goes.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `vector`/`widths`. Hidden
  correctness and timing inputs are used.
- Test your implementation broadly (varying `vector` length, `widths`, and
  every keyword argument), before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares the returned index array
(shape, dtype, and values) against the pinned implementation over a broad
grid of signal lengths, `widths` ranges, and keyword-argument combinations,
including edge cases (empty/flat/length-1 signals, scalar `widths`, a custom
`wavelet` callable, a `window_size` larger than the signal). It also checks
that the solution does not call the pinned target or its private helpers.

Passing solutions are timed against the original on synthetic signals
(Gaussian bumps of varying width/amplitude on a noisy baseline) at several
signal lengths with realistic, fixed-size `widths` ranges. One case uses a
much wider `widths` range relative to the signal length than is typical; it
is measured but excluded from the score, since it's included to catch a
solution that only speeds up the common case at the expense of everything
else. The score is the geometric mean speedup over the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
