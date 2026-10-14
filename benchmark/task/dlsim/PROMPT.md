# Task: make `scipy.signal.dlsim` fast

`/workspace/signal_ltisys.py` is a pinned copy of SciPy's
`scipy/signal/_ltisys.py`. The target is the module-level function
`dlsim(system, u, t=None, x0=None)`. Read it in full before changing
anything, in particular the two `for` loops near the end of the function.

## System representation — required contract

`dlsim` normally accepts `system` as a `dlti` instance, a 3-tuple
`(num, den, dt)`, a 4-tuple `(zeros, poles, gain, dt)`, or a 5-tuple
`(A, B, C, D, dt)` — see the pinned code's system-conversion block at the top
of `dlsim`. **This task only requires the 5-tuple state-space form.**
`solution.py`'s `dlsim` will only ever be called with `system` as a length-5
sequence `(A, B, C, D, dt)` of array_likes plus a scalar sample time (real-
valued `float64`, already 2-D or trivially broadcastable to 2-D, as
`abcd_normalize` would produce). You do not need to handle `dlti` instances,
transfer-function tuples, zeros-poles-gain tuples, or complex-valued system
matrices — none of those are exercised by the verifier. Note that for this
input form the pinned code's `is_ss_input` flag is always `True`, so `dlsim`
always returns the 3-tuple `(tout, yout, xout)` (never the 2-tuple form it
uses for non-state-space systems) — your solution should do the same.

## The mechanism

Given the discrete-time state-space system, `dlsim`:

1. Computes `out_samples` (from `len(u)` if `t is None`, else from
   `t[-1] / dt`), and pre-builds `xout` and `yout` as all-zero arrays of that
   length.
2. If `t` is given, resamples `u` onto the output's time grid with
   `make_interp_spline(t, u, k=1)`; if `t is None`, `u` is already assumed to
   be sampled at `dt` and is used directly.
3. Runs a **Python `for` loop over `out_samples`**, advancing the state one
   step at a time with `xout[i+1] = A @ xout[i] + B @ u_dt[i]` and
   `yout[i] = C @ xout[i] + D @ u_dt[i]` — one pair of small matrix-vector
   products per iteration.
4. Computes the final output row after the loop.

Unlike the continuous-time `lsim`, there is no matrix exponential anywhere in
this path — `A` and `B` are already the discrete-time transition matrices, so
the per-step update is a direct affine recurrence. The cost is entirely the
Python loop over `out_samples`: each iteration does very little numerical
work, so for realistic discrete-time systems (a handful of states, a long
sample sequence) the loop overhead itself is where the wall-clock time goes.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def dlsim(system, u, t=None, x0=None):
    ...
```

It must behave like `scipy.signal.dlsim(system, u, t=t, x0=x0)` from the
pinned source, for `system` given as the 5-tuple `(A, B, C, D, dt)` described
above.

- **Inputs**: `A` is `(n, n)`, `B` is `(n, m)`, `C` is `(p, n)`, `D` is
  `(p, m)` (or broadcastable scalars/1-D arrays, exactly as `abcd_normalize`
  accepts — state-space construction itself is not the optimization target).
  `dt` is a positive scalar. `u` is a 1-D array of length `out_samples`
  (single input) or a 2-D array of shape `(out_samples, m)`. `t`, when given,
  is a 1-D array the same length as `u`, not necessarily sampled at `dt`.
- **Return value**: the 3-tuple `(tout, yout, xout)`. `tout` is 1-D with
  shape `(out_samples,)`. `yout` is 2-D with shape `(out_samples, p)`. `xout`
  is 2-D with shape `(out_samples, n)`. (Note: unlike `lsim`, the pinned code
  never squeezes these — match that.)
- **Values**: match the pinned implementation to the tolerance stated under
  Scoring, for every combination of: `t` given (spline resampling) and `t`
  omitted, `x0` given and omitted (zero by default), single- and
  multi-input systems, single- and multi-output systems, and `dt` values
  other than `1.0`.
- **Error behavior**: the pinned code delegates state-space construction
  (via `abcd_normalize`) to the installed SciPy for the 5-tuple form; raise
  the same exception type as the pinned code when `A`, `B`, `C`, `D` have
  inconsistent shapes.
- The correctness grid also includes state matrices `A` with repeated or
  near-repeated eigenvalues (defective or near-defective systems). Your
  solution must match the pinned reference within tolerance on these too —
  do not assume `A` has a well-conditioned eigenbasis.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_ltisys.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.signal.dlsim` (or recover/call that target
  through introspection, `getattr` tricks, reaching into
  `scipy.signal._ltisys`, reading its source at runtime, etc.). Calling other
  ordinary NumPy/SciPy primitives — `scipy.linalg.eig`, `scipy.signal.lfilter`,
  `scipy.signal.StateSpace`, `scipy.interpolate.make_interp_spline`, matrix
  multiplication, and so on — is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `system`, `u`, or `t`. Hidden
  correctness and timing values are used.
- Test your implementation against the pinned source across small edge
  cases, a mid-size grid, `t` given/omitted, and multi-input/multi-output
  systems, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to the tolerance
below), shapes, dtypes, and exception behavior against the pinned
implementation over a broad grid of discrete-time state-space systems and
`dlsim` keyword combinations, including at least one system with a defective
state matrix. Tolerance: `rtol=1e-8, atol=1e-10` — tighter than `lsim`'s,
since this recurrence involves no matrix exponential. It also checks that the
solution does not simply call `scipy.signal.dlsim`.

Passing solutions are timed against the original on state-space systems with
a small, realistic number of states and a long sample sequence — the regime
in which `dlsim` is actually used in practice. At least one case with a much
larger number of states is also measured (not scored into the main geomean,
but reported) so a solution that only gets fast on tiny systems doesn't look
artificially strong.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
