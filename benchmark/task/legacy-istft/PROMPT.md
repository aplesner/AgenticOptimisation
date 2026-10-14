# Task: make the legacy `scipy.signal.istft` free function fast

`/workspace/signal_spectral_py.py` is a pinned copy of SciPy's
`scipy/signal/_spectral_py.py`. The target is the module-level function
`istft(Zxx, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None,
nfft=None, input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2,
scaling='spectrum')`. Read it in full before changing anything.

**This is NOT the same code as the `stft-forward`/`stft-inverse` tasks.**
Those two tasks target the `stft`/`istft` *methods* of the newer
`ShortTimeFFT` *class*, defined in a completely different pinned file
(`signal_short_time_fft.py`, upstream `scipy/signal/_short_time_fft.py`).
This task targets the older, separate module-level *function*
`scipy.signal.istft` in `scipy/signal/_spectral_py.py` -- a different
implementation of a similar transform, with a different signature, a
different internal structure, and (as described below) an already-batched
FFT step that the `ShortTimeFFT` class does not have. Do not read across
from the `ShortTimeFFT` tasks' solutions expecting them to transfer
directly, and do not use `ShortTimeFFT` (or its `istft` method) as a
shortcut here -- see the anti-cheat rule below.

## The mechanism

After validating and normalizing its arguments (resolving `nperseg`,
`noverlap`, `nfft` from `Zxx`'s shape when left as `None`, rearranging axes
so the frequency axis is second-to-last and the time axis is last, and
building/casting the window), `istft` does this:

```python
ifunc = sp_fft.irfft if input_onesided else sp_fft.ifft
xsubs = ifunc(Zxx, axis=-2, n=nfft)[..., :nperseg, :]

outputlength = nperseg + (nseg - 1) * nstep
x = np.zeros(list(Zxx.shape[:-2]) + [outputlength], dtype=xsubs.dtype)
norm = np.zeros(outputlength, dtype=xsubs.dtype)
...
for ii in range(nseg):
    x[..., ii*nstep:ii*nstep+nperseg] += xsubs[..., ii] * win
    norm[..., ii*nstep:ii*nstep+nperseg] += win**2
```

Note that the inverse FFT (`ifunc`) is already called ONCE, batched over
every segment along the time axis -- `xsubs` holds the reconstructed samples
for all `nseg` segments before the loop even starts. What's left is a plain
Python `for` loop over the segments that windows each segment's samples and
overlap-adds them (and the corresponding normalization weights) into the
output buffer at the appropriate offset. There is no data dependency between
iterations. After the loop, the boundary extension (if any) is trimmed off
both `x` and `norm`, and `x` is divided by `norm` wherever `norm` is
non-tiny.

Profile before you optimize. The batched inverse FFT above already accounts
for a substantial share of the total wall-clock time -- more so as `nperseg`
grows -- so the loop is a real but bounded source of overhead, not the
dominant cost at every window size.

## Required signature

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def istft(Zxx, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None,
          input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2,
          scaling='spectrum'):
    ...
```

It must behave like `scipy.signal.istft(Zxx, fs=fs, window=window,
nperseg=nperseg, noverlap=noverlap, nfft=nfft, input_onesided=input_onesided,
boundary=boundary, time_axis=time_axis, freq_axis=freq_axis, scaling=scaling)`
from the pinned source, and return the same `(t, x)` pair (a 1-D time array
and the reconstructed signal array).

### Preconditions and contract

- `Zxx` is a complex (or real, which gets cast to complex the same way the
  pinned code does) NumPy array of rank >= 2. Its frequency axis and time
  axis are given by `freq_axis`/`time_axis` (defaults `-2`/`-1`); it may have
  additional leading batch dimensions.
- `window` may be a string/tuple name (resolved via `get_window`) or an
  explicit 1-D array of length `nperseg`; a wrong-shaped array window must
  raise the same exception type the pinned code raises.
- `nperseg`, `noverlap`, `nfft` follow the same defaulting/validation rules
  as the pinned code (see the source for the exact formulas, including the
  odd-`nperseg`/no-padding special case and the boundary between "you must
  supply `nperseg`" and "it's inferred from `Zxx.shape[freq_axis]`").
- `input_onesided` selects `scipy.fft.irfft` vs `scipy.fft.ifft` for the
  inverse transform, and also determines whether the final output is cast to
  real (`input_onesided=True`) or left complex (`input_onesided=False`).
- `boundary` controls whether `nperseg // 2` samples are trimmed from each
  end of the reconstructed output.
- `scaling` is `'spectrum'` or `'psd'` and rescales `xsubs` before the
  overlap-add; an invalid value raises the same exception type the pinned
  code raises.
- **Output**: shape and dtype must match the pinned implementation exactly
  (`float64` when `input_onesided=True`, `complex128` otherwise); values must
  match to `rtol=1e-8, atol=1e-9` (not necessarily bit-identical -- summing
  the overlap-add in a different order changes rounding in the last couple
  of bits).
- **Exceptions**: match the pinned code's exception *type* (not message) for:
  `Zxx.ndim < 2`; `freq_axis == time_axis`; `nperseg < 1`; `nfft < nperseg`;
  `noverlap >= nperseg`; a array-valued `window` with the wrong shape/length;
  and an invalid `scaling` value.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_spectral_py.py` or any sibling file from
  the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to the legacy `scipy.signal.istft` (or recover/call it
  through introspection, `getattr` tricks, reading its source at runtime,
  dynamically importing `scipy.signal._spectral_py`, etc.). **Also do not
  delegate to `scipy.signal.ShortTimeFFT`** (its `istft` method, constructed
  via any import path, alias, or `getattr`) -- that class is a different
  implementation of a similar transform (see the disambiguation note above)
  and using it would let you sidestep this task's actual exercise. Calling
  ordinary NumPy/SciPy primitives -- including `scipy.fft.irfft`/`ifft`,
  `scipy.signal.get_window`, `numpy.lib.stride_tricks.sliding_window_view`,
  and so on -- is allowed and expected.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of any argument. Hidden correctness
  and timing values are used.
- Test your implementation against the pinned source across small edge
  cases, several `nperseg`/`noverlap`/`nfft` combinations, both
  `input_onesided` values, `boundary` on/off, non-default `time_axis`/
  `freq_axis`, and a full STFT -> ISTFT round trip using the pinned `stft`,
  before calling it done.

## Scoring

Correctness is a hard gate: shape, dtype, exception type, and value match
(per the tolerance above) against the pinned implementation, over a grid of
`nperseg`/`noverlap`/`nfft` combinations, `input_onesided` on/off, `boundary`
on/off, non-default axis placement, batch dimensions, and full STFT -> ISTFT
round trips (including a complex-signal, two-sided case). It also checks
that the solution does not simply call `scipy.signal.istft` or
`scipy.signal.ShortTimeFFT`.

Passing solutions are timed against the pinned original at the default
`noverlap = nperseg // 2`, across a grid of window sizes and signal lengths.
One additional case uses a much larger window (same 50% overlap), where the
batched inverse FFT dominates total cost far more than the per-segment loop
does; it is measured and reported but excluded from the score, specifically
to catch a solution that wins on the scored cases by regressing this one.
This is a genuinely low-headroom task: unlike most tasks in this benchmark,
the achievable speedup here is modest and shrinks as the window grows, so do
not expect (or chase) a large multiple.

The score is the geometric mean speedup over the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
