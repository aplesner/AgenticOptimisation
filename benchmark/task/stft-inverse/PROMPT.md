# Task: make `scipy.signal.ShortTimeFFT.istft` fast

`/workspace/signal_short_time_fft.py` is a pinned copy of SciPy's
`scipy/signal/_short_time_fft.py`. The target is the `istft` method of the
`ShortTimeFFT` class. Read `ShortTimeFFT.__init__`, `istft`, and the
`dual_win` property before changing anything.

After validating shapes and resolving the slice-index range, `istft`'s core
is the loop around line 1538:

```python
for q_ in range(q0, q1):
    xs = self._ifft_func(S[..., :, q_ - self.p_min]) * self.dual_win
    i0 = q_ * self.hop - self.m_num_mid
    i1 = min(i0 + self.m_num, n_pts+k0)
    j0, j1 = 0, i1 - i0
    if i0 < k0:
        j0 += k0 - i0
        i0 = k0
    x[..., i0-k0:i1-k0] += xs[..., j0:j1]
```

For every time-slice column of `S`, this does one inverse FFT (`_ifft_func`,
the counterpart of `stft`'s `_fft_func`), multiplies by the dual window, and
overlap-adds the result into the output buffer at the appropriate offset.
Like `stft`'s per-segment loop, there is no data dependency between
iterations, and per-call Python/dispatch overhead dominates the wall-clock
cost at realistic segment counts.

### The dual window

`self.dual_win` is a **lazily-cached property**: the first time it is read,
it computes the canonical dual window and caches it on the instance; every
later read on that same instance returns the cached array. If you don't give
`ShortTimeFFT` a `dual_win` at construction, computing it costs
`O(m_num^2 / hop)` -- for a large window with a small hop, that is not free,
and it does not depend on the input signal `S` at all: for a *fixed*
`(win, hop)`, the same dual window is reused for every `istft` call for the
life of the object. `ShortTimeFFT.__init__` also accepts an optional
`dual_win` argument directly -- if you pass one, it's stored as-is and never
recomputed.

## Required signature

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def istft(win, hop, fs, S, *, fft_mode='onesided', mfft=None, phase_shift=0,
          dual_win=None, k0=0, k1=None):
    ...
```

It must behave like

```python
ShortTimeFFT(win, hop, fs, fft_mode=fft_mode, mfft=mfft,
             phase_shift=phase_shift, dual_win=dual_win).istft(S, k0=k0, k1=k1)
```

from the pinned source, with one important consequence of the two
constructor argument names lining up exactly: **if the caller passes a
`dual_win` array, you must use it exactly as given, without recomputing or
validating it beyond what the pinned constructor does** (shape must equal
`win.shape`; must be finite -- raise on violation, matching the pinned
`ValueError`). If `dual_win` is `None` (the default), you must compute the
canonical dual window yourself -- your solution is a single self-contained
function with no persistent object to cache anything on, so this is the only
way a caller who doesn't already have a dual window in hand can get a
correct answer out of you.

The canonical dual window `w_d` for a window `win` and hop size `hop` is
`win / D`, where `D` is the same length as `win` and, writing `w2 = |win|^2`
elementwise, `D` is the sum of `w2` shifted by every multiple of `hop` (in
both directions) that overlaps it: `D[n] = sum_k w2[n + k*hop]` over all
integers `k` for which `n + k*hop` is a valid index into `w2`. (`D[n]` is
always `>= w2[n]` itself, since `k=0` is always included.) If any entry of
`D` is not large enough relative to the window's dtype resolution (this
happens when `hop > len(win)`, among other degenerate cases), the STFT is not
invertible and the pinned code raises `ValueError`; match that.

**Object construction is inside the timed call**, same as the `stft` sibling
task, with one deliberate exception: for the scored performance cases, the
verifier always supplies an explicit, precomputed `dual_win` to *both* the
pinned reference and your solution (computed once, up front, and reused
across all repeated timed calls of a given case) specifically so that the
`O(m_num^2/hop)` one-time cost of computing it is not what gets measured --
the mechanism this task is actually about is the per-segment loop, not dual
window construction. Correctness cases do exercise the `dual_win=None` path,
so it still has to be right.

### Preconditions (guaranteed by the caller)

- `S` is always a **2-D** `complex128` NumPy array, frequency along axis 0
  and time along axis 1 (the pinned method's defaults `f_axis=-2, t_axis=-1`
  -- this task never varies them).
- `win`, `hop`, `fs`, `fft_mode`, `mfft`, `phase_shift` follow the same
  contract as in the `stft` sibling task (see that task's PROMPT if you're
  comparing notes -- `fft_mode` is never `'onesided2X'`).
- `dual_win` is `None`, or a 1-D NumPy array with `dual_win.shape == win.shape`
  and all-finite entries.
- `k0` is always a Python/NumPy integer; `k1` is `None` or a Python/NumPy
  integer.

### Return value

A NumPy array of shape `(k1_ - k0,)` (where `k1_` is the resolved end index,
i.e. `k_max` when `k1` is `None`), `float64` if `fft_mode` is `'onesided'`
and `complex128` otherwise, matching elementwise to `rtol=1e-8, atol=1e-9`
against the pinned implementation's output on the same inputs -- again not
bit-for-bit (this task's own best-known solution measures a worst-case
absolute error around `9e-16`), but a materially wrong reconstruction misses
by far more than rounding noise.

### Exceptions (match the pinned code's exception **type**, not its message)

- If `S.shape[0] != f_pts` (the frequency-axis size implied by `mfft`/
  `fft_mode`), raise the same exception type the pinned code raises.
- If `S.shape[1]` is smaller than the minimum number of slices needed to
  cover `ceil(m_num/2)` samples, raise the same exception type the pinned
  code raises.
- If `dual_win` is given with the wrong shape, raise the same exception type
  the pinned code raises.
- If `dual_win` is `None` and the STFT is not invertible for the given
  `win`/`hop` (e.g. `hop > len(win)`), raise the same exception type the
  pinned code raises.
- If `k0`/`k1` violate the pinned method's ordering/bounds contract
  (`self.k_min <= k0 < k1 <= k_max`, and `k1 - k0 >= ceil(m_num/2)`), raise
  the same exception type the pinned code raises.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_short_time_fft.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `scipy.signal.ShortTimeFFT` (its `istft`/`dual_win`,
  constructed via any import path, `getattr`, or dynamic import), and do not
  delegate to the legacy free function `scipy.signal.istft` either -- that is
  a different implementation of a similar transform and would let you
  sidestep the actual exercise. Calling ordinary NumPy/SciPy primitives,
  including `scipy.fft.irfft`/`ifft`/`ifftshift` and
  `numpy.lib.stride_tricks.sliding_window_view`, is allowed and expected.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of any argument. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source, including a full STFT-
  then-ISTFT round trip, before calling it done.

## Scoring

Correctness is a hard gate: shape, dtype, exception type, and value match
(per the tolerance above) against the pinned implementation, over a grid of
windows, hops, `fft_mode`s, `dual_win` (both supplied and `None`), and
`k0`/`k1` ranges, including a round-trip check (STFT the signal with the
pinned `stft`, then feed the result through your `istft` and compare against
the original signal).

Passing solutions are timed against the pinned original at the default
`fft_mode='onesided'`, across a grid of window lengths, hop sizes, and signal
lengths chosen so the segment count varies meaningfully; every timed case
supplies a precomputed `dual_win` to both implementations, as described
above. One additional case uses a much larger window with few segments, so
most of the cost sits in the inverse FFT itself rather than the per-segment
loop; it is measured and reported but excluded from the score. The score is
the geometric mean speedup over the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
