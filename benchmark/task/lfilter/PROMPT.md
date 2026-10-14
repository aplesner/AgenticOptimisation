# Task: make `scipy.signal.lfilter` fast on the FIR path

`/workspace/signaltools.py` is a pinned copy of SciPy's
`scipy/signal/_signaltools.py`. The target is the module-level function
`lfilter(b, a, x, axis=-1, zi=None)`. Read it in full (it is long) before
changing anything — in particular the branch on `len(a) == 1`.

## The mechanism

`lfilter` has two completely different implementations selected by
`len(a) == 1`:

- **`len(a) > 1` (IIR)**: calls the compiled kernel
  `_sigtools._linear_filter(b, a, x, axis[, zi])` directly. This path is
  already fast and is **not** the optimization target — a submitted solution
  must not regress it (see Scoring).
- **`len(a) == 1` (FIR / no feedback)**: after validating and casting dtypes,
  the actual output is computed with

  ```python
  out_full = np.apply_along_axis(lambda y: np.convolve(b, y), axis, x)
  ```

  `apply_along_axis` is a Python-level loop that calls `np.convolve` once for
  *every* 1-D slice of `x` along `axis`. Each call is compiled, but the
  looping, slicing, and result-stitching around it is pure Python, so this
  path pays per-slice Python overhead instead of batching the convolution
  across slices. This is the headroom to exploit.

  `zi` (initial conditions), when supplied, is handled *inside this same
  branch* — the shape/broadcast validation and the final add of `zi` into
  `out_full` happen before and after the `apply_along_axis` call, but the
  branch selection is still purely `len(a) == 1`. In other words: **giving
  `zi` does not move `lfilter` off the `apply_along_axis` route.** A fast
  solution must batch the `zi` case too, not just the `zi=None` case.

- **Scoping consequence**: the exploitable overhead only shows up when `x`
  has more than one slice along the filtered axis, i.e. `x` is at least 2-D
  (or 1-D with the filter applied and only a single trivial slice — in which
  case `apply_along_axis` loops exactly once and there is nothing to batch).
  **The performance grid therefore always uses multi-dimensional `x`** with
  many slices along the non-filtered axes; a solution that only special-cases
  1-D `x` gains nothing.

Two things that look like free correctness oracles are not exact:
`_sigtools._linear_filter(b, [1.0], x, axis)` (i.e. calling the compiled IIR
kernel with a trivial `a`) and FFT-based convolution both agree with the
pinned `apply_along_axis`/`np.convolve` path only to floating-point
tolerance (~1e-13 to 1e-15 relative for double precision), not bit-for-bit —
the direct convolution and the recursive/FFT paths sum terms in different
orders. **The pinned `signaltools.py` in this workspace is the only
authoritative reference**; do not treat the compiled IIR kernel or an FFT
convolution as ground truth when developing your own solution.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def lfilter(b, a, x, axis=-1, zi=None):
    ...
```

It must behave like `scipy.signal.lfilter(b, a, x, axis=axis, zi=zi)` from
the pinned source, **for both the FIR (`len(a) == 1`) and IIR (`len(a) > 1`)
paths** — this must remain a correct, general-purpose `lfilter`, not a
function that is only fast and correct on FIR inputs. A solution that speeds
up the FIR path but breaks (or silently produces wrong output on) the IIR
path must fail the correctness gate.

Match the pinned implementation's:

- **Values**: matching to tight floating-point tolerance (not bit-for-bit —
  see above) for every valid `(b, a, x, axis, zi)` combination.
- **dtype**: the pinned code promotes `b`, `a`, `x` (and `zi`, if given) via
  `np.result_type` and casts before filtering; match its output dtype for
  real and complex `float32`/`float64` inputs, including mixed-dtype inputs
  (e.g. real `x` with complex `b`).
- **Shape and `axis`**: `x` may be 1-D or N-D; `axis` may be any valid axis,
  including negative. The output has the same shape as `x`.
- **`zi` handling**: when `zi` is `None`, return just `y`. When `zi` is
  given, return the 2-tuple `(y, zf)` exactly as the pinned code does, with
  `zf` holding the final filter delay values, broadcasting singleton `zi`
  dimensions the same way the pinned code does.
- **Error behavior**: raise the same exception types as the pinned code for
  invalid input — non-1-D or empty `b`/`a`, 0-D `x`, `zi` with mismatched
  `ndim`, `zi` with a shape that cannot be reconciled with `x` and `axis`,
  and unsupported dtypes.
- Filter lengths (`len(b)`, `len(a)`) ranging from 1 to long relative to the
  signal length.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signaltools.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.signal.lfilter` (or recover/call that target
  through introspection, `getattr` tricks, reaching into
  `scipy.signal._signaltools`, reading its source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — `np.convolve`,
  `scipy.signal.fftconvolve`, `scipy.linalg`, the compiled `_sigtools`
  kernels, CPU Torch's batched convolution ops, and so on — is allowed and
  encouraged. The point of this task is to batch the per-slice work, not to
  avoid using scipy or numpy.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `b`, `a`, or `x`. Hidden correctness
  and timing shapes are used.
- Test your implementation against the pinned source across FIR and IIR
  filters, 1-D and multi-D `x`, several `axis` values (including negative),
  real and complex dtypes, `zi` given and omitted, and invalid inputs,
  before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to tight
tolerance), shapes, dtypes, the `zi`/`zf` return form, and exception
behavior against the pinned implementation over a broad grid covering both
the FIR and IIR paths, 1-D and multi-D `x`, multiple `axis` values, real and
complex dtypes, and `zi` given/omitted. It also checks that the solution does
not simply call `scipy.signal.lfilter`.

Passing solutions are timed against the original on the FIR path
(`len(a) == 1`) with **multi-dimensional, multi-slice `x`** — this is the
only regime where the pinned implementation's `apply_along_axis` loop has
exploitable overhead. The score is the geometric mean speedup over a grid of
signal length, number of slices, filter length, and axis. At least one IIR
timing case is also measured (not scored into the main geomean, but reported)
to catch solutions that gut IIR performance while chasing FIR speed.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
