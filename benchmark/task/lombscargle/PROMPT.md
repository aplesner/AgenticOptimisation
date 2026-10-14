# Task: make `scipy.signal.lombscargle` fast

`/workspace/signal_spectral_py.py` is a pinned copy of SciPy's
`scipy/signal/_spectral_py.py`. The target is the module-level function
`lombscargle`. Read it before changing anything.

Note up front: as of SciPy 1.18, `lombscargle` is **pure Python/NumPy** —
there is no Cython or compiled kernel backing it any more (older
descriptions of this function are out of date). Every operation you see in
the source is exactly what runs.

The pinned implementation (docstring and `_deprecate_positional_args`
decorator omitted) reshapes its three main inputs into a column vector `x`
(shape `(Nx, 1)`), a column vector `y` (shape `(Nx, 1)`), and a row vector
`freqs` (shape `(1, Nf)`), then:

```python
freqst = freqs * x                       # (Nx, Nf)
coswt = np.cos(freqst)                   # (Nx, Nf)
sinwt = np.sin(freqst)                   # (Nx, Nf)

Y  = np.dot(weights.T, y)
CC = np.dot(weights.T, coswt * coswt)
SS = 1.0 - CC
CS = np.dot(weights.T, coswt * sinwt)
# (if floating_mean: a few more dot products correcting CC/SS/CS)

tau = 0.5 * np.arctan2(2.0 * CS, CC - SS)   # (1, Nf)
freqst_tau = freqst - tau                   # (Nx, Nf), broadcast subtract
coswt_tau = np.cos(freqst_tau)              # (Nx, Nf) -- second full cos()
sinwt_tau = np.sin(freqst_tau)              # (Nx, Nf) -- second full sin()

YC = np.dot(weights_y.T, coswt_tau)
YS = np.dot(weights_y.T, sinwt_tau)
CC = np.dot(weights.T, coswt_tau * coswt_tau)
SS = 1.0 - CC
# (if floating_mean: more corrections; then a, b, pgram, and the
#  normalize branch -- see the pinned source for the rest)
```

i.e. it computes `cos`/`sin` of the full `(Nx, Nf)` matrix `freqst` twice —
once directly, and again after subtracting `tau` (which only varies along
the length-`Nf` axis, not the length-`Nx` axis). `Nx * Nf` transcendental
calls, times two.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def lombscargle(x, y, freqs, *, precenter=False, normalize=False,
                 weights=None, floating_mean=False):
    ...
```

(This is the pinned function's signature with one simplification: the
pinned original defaults `precenter` to an internal sentinel object solely
so it can emit a `DeprecationWarning` when the caller passes it at all —
that warning machinery is not part of this task's correctness contract.
Your `precenter` should just default to `False`. The *numeric* effect of
`precenter=True` — subtract `y.mean()` from `y` before doing anything
else — must still match.)

It must behave like `scipy.signal.lombscargle(x, y, freqs, normalize=normalize,
weights=weights, floating_mean=floating_mean)` from the pinned source (with
`y - y.mean()` pre-applied by you if you want to test `precenter=True`):

- **Shape/dtype**: output is a `(Nf,)` `float64` array, except when
  `normalize='amplitude'`, where it is `complex128`.
- **Values**: match the pinned implementation to float tolerance, across
  `normalize` in `{False, True, 'power', 'normalize', 'amplitude'}`,
  `weights=None` or an explicit non-negative array, `floating_mean` in
  `{False, True}`, and unevenly-sampled (non-uniformly-spaced) `x`.
- `x`, `y`, `freqs`, and `weights` (if given) must all be 1-D and of matching
  non-zero length (`weights` matches `x`/`y`'s length); violating this raises
  `ValueError`, matching the pinned code's message and type (not necessarily
  its exact wording).
- `weights` with any negative entry, or summing to `<= 0`, raises
  `ValueError`.
- An invalid `normalize` value raises `ValueError`.
- Integer or other numeric-but-non-float64 input for `x`/`y`/`freqs` is cast
  to `float64` before use, same as the pinned code.

`x`, `y`, `freqs`, and `weights` are 1-D arrays; there is no batch dimension
to worry about.

Optimize for realistic Lomb-Scargle usage: a modest-to-large number of
(possibly unevenly-spaced) time samples `Nx`, evaluated at a much larger
number of output frequencies `Nf` (this is the whole point of the
algorithm — scanning many candidate frequencies against sparse, uneven
data) — but also the reverse and roughly-equal ratios; don't assume Nx << Nf
specifically, the grid this is scored against is not.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_spectral_py.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.signal.lombscargle` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on input identity. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small edge
  cases, the `normalize`/`floating_mean`/`weights` option combinations, and
  unevenly-sampled `x`, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values to float tolerance,
output shape/dtype, and exception behavior against the pinned implementation
over a grid covering all of the option combinations above. It also checks
that the solution does not simply call `scipy.signal.lombscargle`.

Passing solutions are timed against the original on identical inputs over a
grid of `(Nx, Nf)` sizes at realistic ratios (not just the ratio that
happens to maximize any one implementation's advantage). The score is the
geometric mean speedup over that grid. A tiny-size case is also measured and
must still be correct, but is reported as an unscored regression guard
rather than folded into the geometric mean, since at that size fixed
call/dispatch overhead dominates and there is little speedup to find.

This is a numpy-level ceiling task: profiling shows the achievable speedup
here plateaus at a real but modest multiple — do not expect (or need) an
order of magnitude to do well.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
