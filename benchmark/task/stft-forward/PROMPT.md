# Task: make `scipy.signal.ShortTimeFFT.stft` fast

`/workspace/signal_short_time_fft.py` is a pinned copy of SciPy's
`scipy/signal/_short_time_fft.py`. The target is the `stft` method of the
`ShortTimeFFT` class. Read the `ShortTimeFFT.__init__`, `stft`,
`stft_detrend`, and `_x_slices` methods before changing anything (`stft` is a
one-line wrapper: `return self.stft_detrend(x, None, p0, p1, k_offset=k_offset,
padding=padding, axis=axis)` -- the real work is in `stft_detrend`).

`stft_detrend` validates its arguments, figures out the slice-index range via
`self.p_range(n, p0, p1)`, allocates the complex output array, and then runs

```python
for p_, x_ in enumerate(self._x_slices(x, k_offset, p0, p1, padding)):
    if detr is not None:
        x_ = detr(x_)
    S[..., :, p_] = self._fft_func(x_ * self.win.conj())
```

`_x_slices` is a generator that pads/copies the input once and then, for each
slice index, yields an `m_num`-length window via a plain slice
(`x1[..., k_:k_ + self.m_num]`) -- there is no data dependency between
iterations. `self._fft_func` runs one `scipy.fft` call per segment (which one
depends on `fft_mode`: `rfft` for `'onesided'`, `fft` for `'twosided'`,
`fft`+`fftshift` for `'centered'`), with an optional `np.roll` beforehand when
`phase_shift` is not `None`. Profiling a realistic call shows that the actual
FFT kernel is only a small fraction of the wall-clock time; the rest is
per-segment Python-level looping and dispatch overhead through `_fft_func`,
`scipy.fft`'s backend dispatch, and the slicing/multiply per iteration.

## Required signature

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def stft(win, hop, fs, x, *, fft_mode='onesided', mfft=None, phase_shift=0,
         p0=None, p1=None, k_offset=0, padding='zeros'):
    ...
```

It must behave like

```python
ShortTimeFFT(win, hop, fs, fft_mode=fft_mode, mfft=mfft,
             phase_shift=phase_shift).stft(x, p0=p0, p1=p1,
                                            k_offset=k_offset, padding=padding)
```

from the pinned source. **Object construction is inside the timed call**:
your function receives the raw `win`/`hop`/`fs`/`fft_mode`/`mfft`/`phase_shift`
parameters and must do whatever setup it needs itself, every call. The
verifier does the same for the pinned reference (it builds a fresh
`ShortTimeFFT` object per timed call too), so this is an apples-to-apples
comparison. Construction itself is cheap relative to a realistic segment
count, so this does not materially change the achievable speedup.

### Preconditions (guaranteed by the caller -- you do not need to detect or
handle violations beyond what's listed under "Exceptions" below)

- `x` is always a **1-D** NumPy array (real or complex `float64`/`complex128`).
  There is no `axis` parameter to support -- the pinned method's `axis`
  defaults to `-1` and this task never varies it.
- `win` is always a 1-D, non-empty, finite NumPy array (real or complex).
- `hop` is a Python/NumPy integer `>= 1`.
- `fs` is a positive float.
- `fft_mode` is always one of `'onesided'`, `'twosided'`, `'centered'`
  (never `'onesided2X'` -- that mode requires a `scaling` parameter this
  task does not expose, so it is out of scope).
- `mfft` is `None` (meaning "default to `len(win)`") or a Python/NumPy
  integer `>= len(win)`.
- `phase_shift` is `None` or a Python/NumPy integer.
- `p0`, `p1` are `None` or integers, passed straight through to the pinned
  semantics of `ShortTimeFFT.p_range` (you do not need to re-derive that
  logic from scratch -- reimplement the same bounds check the pinned
  `p_range` does, using `p_min`/`p_max(n)` as it defines them).
- `k_offset` is always a Python/NumPy integer.
- `padding` is always one of `'zeros'`, `'edge'`, `'even'`, `'odd'`.

### Return value

A `complex128` NumPy array of shape `(f_pts, p1_ - p0_)` where `p0_, p1_` are
the resolved slice range (`p_min`/`p_max(n)` when `p0`/`p1` are `None`) and
`f_pts` is `mfft // 2 + 1` when `fft_mode == 'onesided'`, else `mfft` (with
`mfft` defaulting to `len(win)`), matching elementwise -- **both magnitude and
phase** -- to `rtol=1e-8, atol=1e-9` against the pinned implementation's
output on the same inputs. This is not exact bit-for-bit equality: a
correctly-reordered batch of the same FFT calls can differ from the pinned
implementation at the level of floating-point rounding (this task's own
best-known solution measures a worst-case relative error around `1e-13`), but
a materially wrong implementation (wrong window conjugation, wrong slice
boundaries, wrong FFT convention) misses by orders of magnitude more than
that, not by rounding noise.

### Exceptions (match the pinned code's exception **type**, not its message)

- If `x`'s length is less than `ceil(m_num / 2)` (`m_num = len(win)`),
  raise the same exception type the pinned code raises.
- If `x` is complex-valued and `fft_mode` is `'onesided'`, raise the same
  exception type the pinned code raises.
- If `padding` is not one of the four allowed values, raise the same
  exception type the pinned code raises.
- If `mfft < len(win)`, raise the same exception type the pinned code raises.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_short_time_fft.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.signal.ShortTimeFFT` (its `stft`/`stft_detrend`/
  `_x_slices` methods, constructed via any import path, `getattr`, or
  dynamic import), and do not delegate to the legacy free functions
  `scipy.signal.stft` or `scipy.signal.spectrogram` either -- those are a
  different implementation of a similar transform and would let you sidestep
  the actual exercise. Calling ordinary NumPy/SciPy primitives, including
  `scipy.fft.rfft`/`fft`/`fftshift` and `numpy.lib.stride_tricks.sliding_window_view`,
  is allowed and expected.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of any argument. Hidden correctness and
  timing values (different windows, hops, lengths, `fft_mode`s) are used.
- Test your implementation against the pinned source across small edge cases
  and several `fft_mode`/`padding`/`phase_shift` combinations, before
  calling it done.

## Scoring

Correctness is a hard gate: shape, dtype, exception type, and value match
(magnitude and phase, per the tolerance above) against the pinned
implementation, over a grid of windows, hops, `fft_mode`s, `padding` modes,
`phase_shift`, `mfft`, and slice ranges (`p0`/`p1`/`k_offset`), including a
full STFT round-trip check (feeding your STFT output through the pinned
`istft` and comparing against the original signal). It also checks that the
solution does not delegate to `scipy.signal.ShortTimeFFT` or the legacy
`stft`/`spectrogram` functions.

Passing solutions are timed against the pinned original at the default
`fft_mode='onesided'`, across a grid of window lengths, hop sizes, and signal
lengths chosen so the segment count -- and hence the per-segment overhead --
varies meaningfully. One additional case uses a much larger window with few
segments, so most of the cost sits in the FFT itself rather than the
per-segment loop; it is measured and reported but excluded from the score, so
a solution that only helps the many-small-segments case cannot win by
regressing the FFT-bound case. The score is the geometric mean speedup over
the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
